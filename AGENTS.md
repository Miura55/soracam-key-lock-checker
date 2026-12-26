# Repository Guidelines

## Project Structure

- `check_lock.py` contains the CLI, image download and validation, embedded calibration images, and OpenCV detection logic shared with Lambda.
- `lambda/` contains the SORACOM Flux handler, Dockerfile, headless OpenCV dependencies, and AWS SAM configuration. The Docker build context is the repository root so the image can include `check_lock.py`.
- `test_check_lock.py` covers detection. `lambda/test_lambda_function.py` covers the event and response contract, warm-up, and error handling.
- `original.jpg` is a local regression fixture. `key_tracker/` holds reference images, a verification script, and recorded results for the separate `lock_tracker.py` experiment.

## Development and Build Commands

Use Python 3.13 or later and run these commands from the repository root.

- `uv sync --locked` installs dependencies from `uv.lock`.
- `uv run python check_lock.py --file original.jpg` prints the detection result as JSON.
- `uv run python -m unittest -v` runs both test modules.
- `(cd lambda && sam validate --lint && sam build)` validates the template and builds the Lambda image. Install AWS SAM CLI and start Docker first.

## Coding Style and Naming

Use four spaces, `snake_case` for functions and variables, `PascalCase` for classes, and uppercase constants. Follow existing imports such as `cv2 as cv` and `numpy as np`. Keep user-facing reasons in Japanese. No Python formatter or linter is configured.

## Testing Guidelines

Use `unittest` and name test files and methods with the `test_` prefix. Mock network requests. For detector changes, verify horizontal → locked, vertical → unlocked, and obscured → unknown. Check for skipped tests when `original.jpg` is unavailable. No coverage threshold is configured.

## Commits and Pull Requests

History is short. Follow the recent file-prefixed style, for example `check_lock.py: handle obscured thumbturns`. Describe behavior changes, link relevant issues, and report tests run. Include before-and-after JSON for detection or response changes.

## Privacy and Configuration

Keep signed URLs, Slack webhooks, personal AWS profiles, and account-specific ECR URLs out of commits and logs. Set `AWS_PROFILE` locally. Review embedded calibration images and camera fixtures before sharing code or artifacts publicly.
