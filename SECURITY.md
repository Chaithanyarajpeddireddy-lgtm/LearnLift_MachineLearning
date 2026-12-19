# Security & Data Privacy Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `1.1.x` | Yes |
| `1.0.x` | Yes |

## Student Data Privacy Statement

- **In-memory only:** Single-student prediction inputs (`/api/predict`), simulation parameters (`/api/simulate*`), and batch CSV rosters (`/batch`, `/api/batch-predict`) are processed strictly in memory for the lifetime of the request.
- **No persistence or payload logging:** Request bodies and student records are never saved to disk, databases, or application logs (`request_id`, HTTP method, path, status, and duration only).

## Built-in Security Controls

- Strict `Content-Security-Policy` (`script-src 'self'`, `object-src 'none'`, `frame-ancestors 'none'`) alongside `X-Content-Type-Options: nosniff`, `Referrer-Policy`, and `Permissions-Policy`.
- Request payload limits (`MAX_CONTENT_LENGTH`, default `2 MB`) and batch row caps (`LL_BATCH_ROW_CAP`, default `2,000`).
- Endpoint rate limiting (`Flask-Limiter`) and bounded training concurrency (`LL_MAX_TRAINING`).
- Safe error responses masking internal stack traces and filesystem paths behind opaque short error reference IDs.

## Reporting a Vulnerability

Please do not open public issues with exploit details. Report security concerns privately to the maintainers via GitHub Security Advisories on the repository (`Security -> Advisories -> New draft security advisory`) with reproduction steps and affected routes or dependencies.
