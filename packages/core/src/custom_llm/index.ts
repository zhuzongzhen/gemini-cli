/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import type {
  CountTokensResponse,
  GenerateContentResponse,
  GenerateContentParameters,
  CountTokensParameters,
  EmbedContentResponse,
  EmbedContentParameters,
} from '@google/genai';
import OpenAI from 'openai';
import type { ContentGenerator } from '../core/contentGenerator.js';
import type { CustomLLMContentGeneratorConfig, ToolCallMap } from './types.js';
import { extractToolFunctions } from './util.js';
import { ModelConverter } from './converter.js';
import { CustomLLMConfigManager } from '../config/customLLMConfig.js';

export class CustomLLMContentGenerator implements ContentGenerator {
  private model: OpenAI;
  private config: CustomLLMContentGeneratorConfig;

  constructor() {
    const llmConfig = CustomLLMConfigManager.getConfig();

    if (!CustomLLMConfigManager.validateConfig(llmConfig)) {
      throw new Error(
        'Custom LLM configuration is invalid. Please check environment variables.',
      );
    }

    this.config = {
      model: llmConfig.model,
      temperature: llmConfig.temperature,
      max_tokens: llmConfig.maxTokens,
      top_p: llmConfig.topP,
    };

    this.model = new OpenAI({
      apiKey: llmConfig.apiKey,
      baseURL: llmConfig.baseURL,
      dangerouslyAllowBrowser: true,
    });
  }

  /**
   * Asynchronously generates content responses in a streaming fashion.
   * This method converts input request to OpenAI format, invokes model API,
   * and returns an asynchronous generator for real-time processing and streaming of responses.
   * It supports tool calls and uses a ToolCallMap to track tool invocation states.
   * @param request - Parameters for generating content, including prompts and configuration.
   * @returns An asynchronous generator that yields GenerateContentResponse objects
   *          until the stream ends or termination conditions are met.
   * @remarks This method is ideal for scenarios requiring real-time interaction, such as chat interfaces
   * or interactive applications. Stream responses are processed incrementally via ModelConverter.
   */
  async generateContentStream(
    request: GenerateContentParameters,
    _userPromptId: string,
  ): Promise<AsyncGenerator<GenerateContentResponse>> {
    const messages = ModelConverter.toOpenAIMessages(request);
    const tools = extractToolFunctions(request.config) || [];
    const stream = await this.model.chat.completions.create({
      messages,
      stream: true,
      tools,
      stream_options: { include_usage: true },
      ...this.config,
    });
    const map: ToolCallMap = new Map();
    return (async function* (): AsyncGenerator<GenerateContentResponse> {
      for await (const chunk of stream as AsyncIterable<unknown>) {
        const { response } = ModelConverter.processStreamChunk(
          chunk as OpenAI.Chat.Completions.ChatCompletionChunk,
          map,
        );
        if (response) {
          yield response;
        }
      }
    })();
  }

  /**
   * Asynchronously generates a complete content response.
   * This method converts input request to OpenAI format, invokes model API,
   * and waits for the full response before converting it to Gemini API format.
   * @param request - Parameters for generating content, including prompts and configuration.
   * @returns A promise resolving to a complete GenerateContentResponse object.
   * @remarks This method is suitable for scenarios requiring the entire response at once,
   * such as batch processing or non-interactive applications.
   */
  async generateContent(
    request: GenerateContentParameters,
    _userPromptId: string,
  ): Promise<GenerateContentResponse> {
    const messages = ModelConverter.toOpenAIMessages(request);
    const completion = await this.model.chat.completions.create({
      messages,
      stream: false,
      ...this.config,
    });

    return ModelConverter.toGeminiResponse(completion);
  }

  /**
   * Counts total number of tokens in the given request contents.
   * This function approximates token count by analyzing different types of content
   * (English words, Chinese characters, numbers, punctuations, and spaces)
   * and applying different weighting factors to each type.
   */
  async countTokens(
    request: CountTokensParameters,
  ): Promise<CountTokensResponse> {
    const messages = ModelConverter.toOpenAIMessages(request);
    const text = messages
      .map((m: OpenAI.Chat.Completions.ChatCompletionMessageParam) =>
        typeof m.content === 'string' ? m.content : '',
      )
      .join(' ');
    const englishWords = (text.match(/[a-zA-Z]+[']?[a-zA-Z]*/g) || []).length;
    const chineseChars = (text.match(/[\u4e00-\u9fff]/g) || []).length;
    const numbers = (text.match(/\b\d+\b/g) || []).length;
    const punctuations = (
      text.match(/[.,!?;:"'(){}[\]<>@#$%^&*\-_+=~`|\\/]/g) || []
    ).length;
    const spaces = Math.ceil((text.match(/\s+/g) || []).length / 5);
    const totalTokens = Math.ceil(
      englishWords * 1.2 +
        chineseChars * 1 +
        numbers * 0.8 +
        punctuations * 0.5 +
        spaces,
    );
    return {
      totalTokens,
    };
  }

  /**
   * This function has not been implemented yet.
   */
  async embedContent(
    _request: EmbedContentParameters,
  ): Promise<EmbedContentResponse> {
    throw new Error(
      'Embed content is not supported in CustomLLMContentGenerator',
    );
  }
}
