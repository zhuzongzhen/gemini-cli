/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import type OpenAI from 'openai';
import type {
  Part,
  Content,
  ContentListUnion,
  GenerateContentConfig,
} from '@google/genai';

/**
 * Extracts the answer part from LLM output
 * @param text LLM output string
 * @returns Extracted answer text
 */
export function extractAnswer(text: string): string {
  const startTags = ['<think>', '<thinking>'];
  const endTags = ['</think>', '</thinking>'];
  for (let i = 0; i < startTags.length; i++) {
    const start = startTags[i];
    const end = endTags[i];
    if (text.includes(start) && text.includes(end)) {
      const partsBefore = text.split(start);
      const partsAfter = partsBefore[1].split(end);
      return (partsBefore[0].trim() + ' ' + partsAfter[1].trim()).trim();
    }
  }
  return text;
}

/**
 * Extracts JSON from LLM output
 * @param output LLM output string
 * @returns Extracted JSON object
 */
export function extractJsonFromLLMOutput(output: string): unknown {
  if (output.trim().startsWith('<think')) {
    output = extractAnswer(output);
  }
  try {
    const json = JSON.parse(output);
    return json;
  } catch {
    // ...
  }
  const jsonStart = output.indexOf('```json');
  const jsonEnd = output.lastIndexOf('```');
  if (jsonStart !== -1 && jsonEnd !== -1) {
    const jsonString = output.substring(jsonStart + 7, jsonEnd);
    try {
      const json = JSON.parse(jsonString);
      return json;
    } catch (error) {
      console.error('Failed to parse JSON:', { error, llmResponse: output });
      return undefined;
    }
  } else {
    console.error('LLM output not in expected format:', output);
    return undefined;
  }
}

/**
 * Convert type values to lowercase
 */
function convertTypeValuesToLowerCase(obj: unknown): unknown {
  if (Array.isArray(obj)) {
    return obj.map((item) => convertTypeValuesToLowerCase(item));
  }
  if (obj !== null && typeof obj === 'object') {
    const newObj: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(obj)) {
      if (key === 'minLength' || key === 'minItems') {
        continue;
      }
      if (key === 'type') {
        if (typeof value === 'string') {
          newObj[key] = value.toLowerCase();
        } else if (value === null || value === undefined) {
          // 如果type为null或undefined，默认设置为object
          newObj[key] = 'object';
        } else if (Array.isArray(value)) {
          // 如果type是数组（如 ['string', 'null']），转换为字符串
          newObj[key] = value
            .filter((v) => v !== null)
            .map((v) => (typeof v === 'string' ? v.toLowerCase() : v))
            .join(',');
        } else {
          newObj[key] = value;
        }
      } else {
        newObj[key] = convertTypeValuesToLowerCase(value);
      }
    }
    return newObj;
  }
  return obj;
}

/**
 * Converts Gemini tool function declarations to OpenAI-compatible tool array format
 * @param requestConfig Gemini generate content config (containing tool declarations)
 * @returns OpenAI tool call format array, undefined if no tools
 */
export function extractToolFunctions(
  requestConfig: GenerateContentConfig | undefined,
): OpenAI.Chat.Completions.ChatCompletionTool[] | undefined {
  if (!requestConfig?.tools) return undefined;
  const result: OpenAI.Chat.Completions.ChatCompletionTool[] = [];
  for (const tool of requestConfig.tools) {
    if ('functionDeclarations' in tool) {
      for (const func of tool.functionDeclarations || []) {
        const originalParams = func.parameters;

        let convertedParams = {};
        if (originalParams) {
          convertedParams = convertTypeValuesToLowerCase(
            originalParams,
          ) as Record<string, unknown>;
        } else {
          // 如果parameters为undefined，提供默认的空对象schema
          convertedParams = {
            type: 'object',
            properties: {},
            required: [],
          };
        }

        result.push({
          type: 'function',
          function: {
            name: func.name || '',
            description: func.description || '',
            parameters: convertedParams,
          },
        });
      }
    }
  }
  return result;
}

/**
 * Normalize contents to a Content[] array
 * @param contents Gemini content list union
 * @returns Normalized Content[] array
 */
export function normalizeContents(contents: ContentListUnion): Content[] {
  if (Array.isArray(contents)) {
    return contents.map((item) => {
      if (typeof item === 'string') {
        return {
          role: 'user',
          parts: [{ text: item }],
        };
      }
      if (typeof item === 'object' && item !== null && 'parts' in item) {
        return item;
      }
      return {
        role: 'user',
        parts: [item as Part],
      };
    });
  }
  if (typeof contents === 'string') {
    return [
      {
        role: 'user',
        parts: [{ text: contents }],
      },
    ];
  }
  if (
    typeof contents === 'object' &&
    contents !== null &&
    'parts' in contents
  ) {
    return [contents];
  }
  return [
    {
      role: 'user',
      parts: [contents as Part],
    },
  ];
}

/**
 * Check if a part is a valid function call
 */
export function isValidFunctionCall(part: Part): part is {
  functionCall: { name: string; args: Record<string, unknown>; id?: string };
} {
  if (typeof part !== 'object' || part === null) {
    return false;
  }
  const { functionCall } = part;
  if (functionCall === undefined) {
    return false;
  }
  return (
    typeof functionCall.name === 'string' && functionCall.args !== undefined
  );
}

/**
 * Check if a part is a valid function response
 */
export function isValidFunctionResponse(part: Part): part is {
  functionResponse: {
    id: string;
    name: string;
    response: { output?: string; error?: string };
  };
} {
  if (typeof part !== 'object' || part === null) {
    return false;
  }
  const { functionResponse } = part;
  if (functionResponse === undefined) {
    return false;
  }
  const isValidId = typeof functionResponse.id === 'string';
  const isValidName = typeof functionResponse.name === 'string';
  const hasValidResponse = (() => {
    if (functionResponse.response === undefined) {
      return false;
    }
    return (
      typeof functionResponse.response['output'] === 'string' ||
      typeof functionResponse.response['error'] === 'string'
    );
  })();
  return isValidId && isValidName && hasValidResponse;
}

/**
 * 从环境变量获取自定义LLM配置
 */
export function getCustomLLMConfigFromEnv() {
  return {
    apiKey: process.env['CUSTOM_LLM_API_KEY'] || '',
    baseURL: process.env['CUSTOM_LLM_ENDPOINT'] || '',
    model: process.env['CUSTOM_LLM_MODEL'] || 'Qwen/Qwen3-8B',
    temperature: parseFloat(process.env['CUSTOM_LLM_TEMPERATURE'] || '0.7'),
    maxTokens: parseInt(process.env['CUSTOM_LLM_MAX_TOKENS'] || '4096', 10),
    topP: parseFloat(process.env['CUSTOM_LLM_TOP_P'] || '1.0'),
  };
}

/**
 * 验证自定义LLM配置是否完整
 */
export function validateCustomLLMConfig(
  config: ReturnType<typeof getCustomLLMConfigFromEnv>,
): boolean {
  return !!(config.apiKey && config.baseURL && config.model);
}

/**
 * 将自定义LLM配置转换为OpenAI配置格式
 */
export function convertToOpenAIConfig(
  config: ReturnType<typeof getCustomLLMConfigFromEnv>,
) {
  return {
    apiKey: config.apiKey,
    baseURL: config.baseURL,
    defaultParams: {
      model: config.model,
      temperature: config.temperature,
      max_tokens: config.maxTokens,
      top_p: config.topP,
    },
  };
}
