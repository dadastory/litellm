# SOLOMON native gateway fork

Based on BerriAI/litellm **v1.114.2**, merged into branch
`solomon`. Upstream owns provider transport, protocol conversion,
credentials, routing, persistence, retries and accounting. No SOLOMON callback
or independent provider implementation is introduced

Maintained differences:

- Preserve explicit thinking disablement during native signature-error recovery and log only HTTP status, attempt, thinking mode and retry decision for request failures
- Reuse native overlap-aware URL composition for Anthropic Messages and Chat execution, preserving proxy prefixes, versioned bases, complete endpoints, query parameters and the explicit Chat suffix-disable setting
- Inherit public catalog metadata by the same terminal model ID across transport providers, without an alias table; keep cross-provider registrations and custom zero prices on the requested channel key without changing the reference provider
- Treat missing token observations consistently with native usage fallbacks and schema defaults, preserving queued spend rows, observed zero counts and calculated fees without broadening poison-row rejection
- Compose shared extra-parameter drops with deployment and request additions without changing scalar precedence or persisted lists
- Supplier-scoped HTTP/HTTPS proxy credentials and certificate policy, using native HTTPX transports and credential encryption; request context and native client-cache identity isolate concurrent routes. Native credential creation can inherit transport fields server-side for an additional supplier key.
- Select LiteLLM’s native Python Messages transport for both health and serving.
  The upstream Rust-only route bypasses HTTPX proxy settings and repeats the
  version segment on some Anthropic base URLs. The compiled Rust router still
  owns deployment selection and Python request shaping merges the parameter drops.
- Validate the package catalog prefetched at image build through the native Rust
  loader, falling back to the extension's compiled copy if unavailable or rejected.
- Keep numeric OpenAI discovery HTTP status failures.
- For custom Anthropic discovery, retry the same URL once with the native Bearer
  helper after standard authentication returns 401/403. Official Anthropic keeps
  its standard behavior. Keep upstream pagination and URL normalization.
- Expose selected-deployment discovery through a private administrator-only
  `/model/discovery` route, reusing native credentials, provider implementations,
  cache and wildcard normalization. Return safe numeric failure status only.
- Forward native Messages endpoint metadata through `/health/test_connection`.
  Permit endpoint drafts without overriding stored ownership metadata; do not
  inherit a different credential's conversation route. A missing explicit member
  ID cannot fall back to a same-name deployment.

Upstream v1.114.2 supplies `anthropic_messages` health checks, custom OpenAI
discovery path handling and generic Responses output translation. The probes
cover these behaviors without duplicating the upstream code. The frozen lock
uses UV 0.14.0 and the upstream three-day release window. Expired package
exceptions and the old OpenTelemetry override have been removed.
SOLOMON builds the Python
package from this checkout over the matching official runtime, retaining its
frozen dependencies and compiled Rust extension. No string-replacement patch
scripts run during build or startup

The parent project executes these regressions during its host Docker Compose build:

```sh
LITELLM_LOCAL_MODEL_COST_MAP=True python flashyun/verify_discovery.py
LITELLM_LOCAL_MODEL_COST_MAP=True python flashyun/verify_messages_health.py
LITELLM_LOCAL_MODEL_COST_MAP=True python flashyun/verify_health_endpoint.py
LITELLM_LOCAL_MODEL_COST_MAP=True python flashyun/verify_outbound_proxy.py
```

They use synthetic credentials and in-process HTTP transports or loopback only.
The route matrix compares native Messages serving and health checks for default,
Chat Completions, Responses, native Messages and Anthropic configurations. An
unsupported Responses endpoint must fail both calls instead of producing a false
successful connection check. Management regressions cover explicit member IDs,
draft endpoint selection and authoritative ownership metadata

For upgrades, fetch upstream and merge the reviewed stable release into this
branch first. Recheck/remove differences absorbed upstream, run these probes,
commit/push the branch, then update the parent submodule pointer, matching base
image and generated OpenAPI/client provenance together. Runtime credentials and
existing user configuration must remain unchanged by this workflow
