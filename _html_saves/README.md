# HTML Saves

Browser-saved pages (File → Save Page As) from AI chat sessions, GitHub discussions, or research references related to the SurpriseLearner / GRRI project.

## Contents

Drop `.html` / `.mhtml` / `.htm` files here. Associated resource folders (e.g. `filename_files/`) can live alongside their parent `.html`.

## Why this folder exists

- Keep HTML saves isolated from source code so they don't pollute build or lint tooling
- Preserve conversation context without committing it into the main codebase
- Single place to look when reconstructing session history

## Notes

- These files are version-controlled on this branch only; they are **not** expected to merge into `main`
- Large `.mhtml` files may be better stored in OneDrive / SharePoint and referenced by URL here instead
