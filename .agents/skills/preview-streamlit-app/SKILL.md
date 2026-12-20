---
name: preview-streamlit-app
description: Preview the Streamlit app in a browser. Use when a task requires viewing or interacting with the app.
---

# Preview Streamlit app

## Requirements

Requires browser use. If unavailable, report it to the user before starting.

## Workflow

1. Use port 8599, reserved by convention for agent previews. If occupied, report it to the user.

2. Run from the repository root:

   ```sh
   uv run streamlit run src/college_football_rankings/app.py \
     --server.port=8599 \
     --server.address=localhost \
     --server.headless=true \
     --server.runOnSave=true
   ```

3. Open `http://localhost:8599` with the available browser tools, adding query parameters when needed. Reuse the tab throughout the task.

4. Explore the app.

5. At the end, close the tabs you opened and stop the server you started.
