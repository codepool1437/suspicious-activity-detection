# Deployment

## Local usage

From the repository root, activate your existing Python environment and run:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run frontend/app.py
```

For a fresh environment, use `py -3.12 -m venv .venv` first.

Test with short, authorized clips. The existing pretrained YOLO weights may be downloaded on first use; the custom hoodie weight is committed. The original MP4V encoder may require a compatible local player. Review saved outputs in the app using browser-compatible MP4/H.264 or WebM files.

## Streamlit Community Cloud

1. Open https://share.streamlit.io and connect GitHub.
2. Create an app from an existing repository.
3. Set repository to `codepool1437/suspicious-activity-detection`, branch to `main`, and main file path to `frontend/app.py`.
4. Prefer a Python 3.12 runtime if available. Choose an available subdomain and deploy.
5. Check the build logs and test every module with short clips before sharing the URL.

Cloud CPU and memory limits may prevent long or compute-intensive video processing. The first run may also need pretrained weights. If cloud inference is unreliable, use the locally recorded demo as evidence of the workflow. Do not claim production readiness or verified cloud performance without testing.

Use only authorized test footage. Uploads to a hosted app are processed on the server; the review tab does not rerun inference.

## References

- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies
- https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app
