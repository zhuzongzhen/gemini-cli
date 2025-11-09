/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * 自定义LLM配置管理
 */

export interface CustomLLMConfig {
  apiKey: string;
  baseURL: string;
  model: string;
  temperature: number;
  maxTokens: number;
  topP: number;
}

export class CustomLLMConfigManager {
  private static readonly ENV_PREFIX = 'CUSTOM_LLM_';

  /**
   * 从环境变量获取配置
   */
  static getConfig(): CustomLLMConfig {
    return {
      apiKey: process.env[`${this.ENV_PREFIX}API_KEY`] || '',
      baseURL: process.env[`${this.ENV_PREFIX}ENDPOINT`] || '',
      model: process.env[`${this.ENV_PREFIX}MODEL`] || 'Qwen/Qwen3-8B',
      temperature: parseFloat(
        process.env[`${this.ENV_PREFIX}TEMPERATURE`] || '0.7',
      ),
      maxTokens: parseInt(
        process.env[`${this.ENV_PREFIX}MAX_TOKENS`] || '4096',
        10,
      ),
      topP: parseFloat(process.env[`${this.ENV_PREFIX}TOP_P`] || '1.0'),
    };
  }

  /**
   * 验证配置是否有效
   */
  static validateConfig(config: CustomLLMConfig): boolean {
    return !!(config.apiKey && config.baseURL && config.model);
  }

  /**
   * 获取所有支持的环境变量名称
   */
  static getEnvironmentVariables(): string[] {
    return [
      `${this.ENV_PREFIX}API_KEY`,
      `${this.ENV_PREFIX}ENDPOINT`,
      `${this.ENV_PREFIX}MODEL`,
      `${this.ENV_PREFIX}TEMPERATURE`,
      `${this.ENV_PREFIX}MAX_TOKENS`,
      `${this.ENV_PREFIX}TOP_P`,
      'USE_CUSTOM_LLM',
    ];
  }

  /**
   * 获取环境变量配置示例
   */
  static getEnvExample(): string {
    return `
# 自定义LLM环境变量配置示例
export USE_CUSTOM_LLM=true
export CUSTOM_LLM_API_KEY=sk-your-api-key-here
export CUSTOM_LLM_ENDPOINT=https://api.siliconflow.cn
export CUSTOM_LLM_MODEL=Qwen/Qwen3-8B
export CUSTOM_LLM_TEMPERATURE=0.7
export CUSTOM_LLM_MAX_TOKENS=4096
export CUSTOM_LLM_TOP_P=1.0
    `.trim();
  }
}
