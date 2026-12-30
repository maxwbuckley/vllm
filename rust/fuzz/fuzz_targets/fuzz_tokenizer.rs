// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use vllm_tokenizer::test_utils::TestTokenizer;
use vllm_tokenizer::{Tokenizer, parse_checkpoint_json};

#[derive(Arbitrary, Debug)]
struct TokenizerFuzzInput {
    json_text: String,
    prompt_text: String,
    token_ids: Vec<u16>,
    skip_special: bool,
    min_bytes_to_buffer: u8,
}

fuzz_target!(|input: TokenizerFuzzInput| {
    // 1. Fuzz checkpoint JSON5 parser (must never panic on malformed input).
    let _ = parse_checkpoint_json::<serde_json::Value>(&input.json_text);

    // 2. Fuzz TestTokenizer encode/decode and incremental decode stream.
    let tokenizer = TestTokenizer::new()
        .with_special_token("<|im_start|>", 256)
        .with_special_token("<|im_end|>", 257)
        .with_special_token("<think>", 258)
        .with_special_token("</think>", 259)
        .with_regular_token("<tool_call>", 260);

    if let Ok(ids) = tokenizer.encode(&input.prompt_text, false) {
        let decoded = tokenizer
            .decode(&ids, false)
            .expect("decoding freshly encoded byte/token IDs must succeed");
        assert_eq!(decoded, input.prompt_text);
    }

    // Clamp IDs to valid vocabulary range (0..=260) and exercise streaming decode.
    let bounded_ids: Vec<u32> = input
        .token_ids
        .iter()
        .take(256)
        .map(|&id| u32::from(id) % 261)
        .collect();
    let mut stream = tokenizer.create_decode_stream(
        &[],
        input.skip_special,
        usize::from(input.min_bytes_to_buffer % 16),
    );
    for &tid in &bounded_ids {
        let _ = stream.preview_token(tid);
        let _ = stream.push_token(tid);
        while stream.next_chunk().is_some() {}
    }
    let _ = stream.flush(None);
});
