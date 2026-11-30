# Direct OpenAI light-model migration

- Scope: Paul requested Luna in place of the retiring GPT-5 Mini default. OpenAI documents the exact model ID as `gpt-6-luna` and recommends Responses for tool calls with reasoning enabled. Preserve LangChain, provider selection, explicit model IDs, and existing endpoints for all other models.
- Request controls: keep timeout, streaming preference, reasoning effort, output limit, and explicit extra-body parameters. Omit legacy sampling/seed parameters on Luna. Use `store=False` by default; this setting does not imply Zero Data Retention. Do not add server-side conversation chaining.
- Compatibility: preserve LangChain tool metadata and usage tracking; text consumers extract text blocks. Preserve the caller-owned message history and normal retry handling. No background mode, batching, hosted tools, compaction, new caching policy, or tool changes are needed for this scoped migration.
- Verification: simulate HTTP requests and tool/result handling offline; check the PAR GPT selector and helper context against the patched library. No credentials, live inference, installation, or publication.
