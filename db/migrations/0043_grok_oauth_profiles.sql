-- Grok OAuth profiles store a sealed token bundle in api_key. The idempotent
-- schema supplies the same CHECK; this migration records the feature version
-- and widens databases whose 0014 constraint is already applied.
ALTER TABLE llm_profiles DROP CONSTRAINT IF EXISTS llm_profiles_format_check;
ALTER TABLE llm_profiles ADD CONSTRAINT llm_profiles_format_check
    CHECK (format IN ('openai','anthropic','openai-responses','ollama','bedrock-gateway','grok-oauth'));
