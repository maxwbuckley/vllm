// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#![no_main]

use std::sync::Arc;

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use vllm_parser::reasoning::{
    DeepSeekR1ReasoningParser, Qwen3ReasoningParser, ReasoningParser,
};
use vllm_parser::tool::{
    HermesToolParser, Qwen3JsonToolParser, ToolParser, ToolParserContext, ToolParserOutput,
};
use vllm_parser::unified::{Gemma4UnifiedParser, UnifiedParser, UnifiedParserOutput};
use vllm_tokenizer::test_utils::TestTokenizer;
use vllm_tokenizer::{DecodedText, DynTokenizer};

#[derive(Arbitrary, Debug)]
struct ParserFuzzInput {
    selector: u8,
    chunks: Vec<String>,
}

fn build_tokenizer() -> DynTokenizer {
    Arc::new(
        TestTokenizer::new()
            .with_special_token("<think>", 256)
            .with_special_token("</think>", 257)
            .with_special_token("<tool_call>", 258)
            .with_special_token("</tool_call>", 259)
            .with_special_token("<|channel>", 260)
            .with_special_token("<channel|>", 261),
    )
}

fn fuzz_tool_parser(parser: &mut dyn ToolParser, chunks: &[String]) {
    let mut out = ToolParserOutput::default();
    for chunk in chunks {
        if parser
            .parse_into(DecodedText::unattributed(chunk.as_str()), &mut out)
            .is_err()
        {
            let _ = parser.reset();
        }
    }
    if parser.finish().is_err() {
        let _ = parser.reset();
    }
}

fn fuzz_reasoning_parser(parser: &mut dyn ReasoningParser, chunks: &[String]) {
    let _ = parser.initialize(&[]);
    for chunk in chunks {
        let _ = parser.push(DecodedText::unattributed(chunk.as_str()));
    }
    let _ = parser.finish();
}

fn fuzz_unified_parser(parser: &mut dyn UnifiedParser, chunks: &[String]) {
    let _ = parser.initialize(&[]);
    let mut out = UnifiedParserOutput::default();
    for chunk in chunks {
        if parser
            .parse_into(DecodedText::unattributed(chunk.as_str()), &mut out)
            .is_err()
        {
            let _ = parser.reset();
        }
    }
    if parser.finish().is_err() {
        let _ = parser.reset();
    }
}

fuzz_target!(|input: ParserFuzzInput| {
    let tokenizer = build_tokenizer();
    let ctx = ToolParserContext {
        tools: &[],
        tokenizer: Arc::clone(&tokenizer),
    };

    match input.selector % 5 {
        0 => {
            if let Ok(mut parser) = HermesToolParser::create(ctx) {
                fuzz_tool_parser(parser.as_mut(), &input.chunks);
            }
        }
        1 => {
            if let Ok(mut parser) = Qwen3JsonToolParser::create(ctx) {
                fuzz_tool_parser(parser.as_mut(), &input.chunks);
            }
        }
        2 => {
            if let Ok(mut parser) = Qwen3ReasoningParser::new(tokenizer) {
                fuzz_reasoning_parser(&mut parser, &input.chunks);
            }
        }
        3 => {
            if let Ok(mut parser) = DeepSeekR1ReasoningParser::new(tokenizer) {
                fuzz_reasoning_parser(&mut parser, &input.chunks);
            }
        }
        _ => {
            if let Ok(mut parser) = Gemma4UnifiedParser::new(&[], tokenizer) {
                fuzz_unified_parser(&mut parser, &input.chunks);
            }
        }
    }
});
