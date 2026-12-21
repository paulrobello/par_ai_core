# Direct OpenAI light-model migration

- Scope: Paul requested Luna in place of the retiring GPT-5 Mini default. OpenAI documents the exact model ID as `gpt-6-luna` and recommends Responses for tool calls with reasoning enabled. Preserve LangChain, provider selection, explicit model IDs, and existing endpoints for all other models.
- Request controls: keep timeout, streaming preference, reasoning effort, output limit, and explicit extra-body parameters. Omit legacy sampling/seed parameters on Luna. Use `store=False` by default; this setting does not imply Zero Data Retention. Do not add server-side conversation chaining.
- Compatibility: preserve LangChain tool metadata and usage tracking; text consumers extract text blocks. Preserve the caller-owned message history and normal retry handling. No background mode, batching, hosted tools, compaction, new caching policy, or tool changes are needed for this scoped migration.
- Verification: simulate HTTP requests and tool/result handling offline; check the PAR GPT selector and helper context against the patched library. No credentials, live inference, installation, or publication.

# December 21 lifecycle audit

- Scope: direct OpenAI standard and vision defaults shift from GPT-5.1 to GPT-6.1 Terra; Luna remains light. Migrate the models only, no additional endpoint options or orchestration. Terra uses the existing Luna Responses compatibility path: tool and structured outputs, streamed/nonstreamed, `store=False`, no previous-response chaining, no legacy sampling parameters. Explicit model names and other endpoints remain configurable.
- Official [deprecations](https://developers.openai.com/api/docs/deprecations) recommend Sol for GPT-5.1, but at standard short-context rates Terra is $1/$5 per million input/output tokens against $1.25/$10 for GPT-5.1 and $2/$10 for Sol. Terra supports text, vision, tools and structured outputs. Recommend Terra on cost/capabilities, not a claim of measured task quality. No live inference or credential setup.
- Preserve output/limits/history/usage where possible. Use mocked HTTP tool round trips and structured extraction tests; no real production calls. See docs/model-lifecycle.md for other provider decisions.
