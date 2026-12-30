// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#![no_main]

use std::collections::HashMap;
use std::sync::Arc;

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use vllm_chat::{
    AssistantContentBlock, AssistantToolCall, ChatMessage, ChatRenderer, ChatRequest,
    Qwen4ChatRenderer,
};
use vllm_text::Prompt;
use vllm_tokenizer::test_utils::TestTokenizer;

const IM_START_ID: u32 = 256;
const IM_END_ID: u32 = 257;
const TOOL_CALL_OPEN_ID: u32 = 258;
const TOOL_CALL_CLOSE_ID: u32 = 259;
const THINK_OPEN_ID: u32 = 260;
const THINK_CLOSE_ID: u32 = 261;

#[derive(Arbitrary, Debug)]
struct RendererFuzzInput {
    user_text: String,
    assistant_text: String,
    tool_name: String,
    tool_arguments: String,
    include_assistant_turn: bool,
}

fuzz_target!(|input: RendererFuzzInput| {
    let tokenizer = Arc::new(
        TestTokenizer::new()
            .with_special_token("<|im_start|>", IM_START_ID)
            .with_special_token("<|im_end|>", IM_END_ID)
            .with_special_token("<tool_call>", TOOL_CALL_OPEN_ID)
            .with_special_token("</tool_call>", TOOL_CALL_CLOSE_ID)
            .with_special_token("<think>", THINK_OPEN_ID)
            .with_special_token("</think>", THINK_CLOSE_ID),
    );
    let renderer = Qwen4ChatRenderer::new(tokenizer, HashMap::new());

    // 1. Single user turn: arbitrary user content must never inject extra
    // control tokens (`<|im_end|>`, `<think>`, `</think>`).
    let single_turn = ChatRequest {
        messages: vec![ChatMessage::user(input.user_text.clone())],
        ..ChatRequest::for_test()
    };
    if let Ok(rendered) = renderer.render(&single_turn)
        && let Prompt::TokenIds(ids) = rendered.prompt
    {
        assert!(
            ids.iter().filter(|&&id| id == IM_END_ID).count() <= 2,
            "user text injected <|im_end|>"
        );
        assert!(
            ids.iter().filter(|&&id| id == THINK_OPEN_ID).count() <= 1,
            "user text injected <think>"
        );
        assert_eq!(
            ids.iter().filter(|&&id| id == THINK_CLOSE_ID).count(),
            0,
            "user text injected </think>"
        );
    }

    // 2. Multi-turn with arbitrary (possibly malformed) replayed tool-call JSON:
    // must render best-effort without panicking.
    if input.include_assistant_turn {
        let multi_turn = ChatRequest {
            messages: vec![
                ChatMessage::user(input.user_text),
                ChatMessage::assistant_blocks(vec![
                    AssistantContentBlock::Text {
                        text: input.assistant_text,
                        phase: None,
                    },
                    AssistantContentBlock::ToolCall(AssistantToolCall {
                        id: "call_0".to_string(),
                        name: input.tool_name,
                        arguments: input.tool_arguments,
                    }),
                ]),
                ChatMessage::tool_response("ok", "call_0"),
            ],
            ..ChatRequest::for_test()
        };
        let _ = renderer.render(&multi_turn);
    }
});
