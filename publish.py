"""Upload the fine-tuned model (and, optionally, the Space) to Hugging Face.

First sign in on your own computer:  hf auth login
Never put a token in this file. Then run:
    python publish.py --username YOUR_HF_USERNAME                (model only)
    python publish.py --username YOUR_HF_USERNAME --with-space   (model and Space)
"""

import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

PLACEHOLDER = "YOUR-USERNAME/lakeshore-ticket-sorter"


def publish_model(api: HfApi, model_id: str, model_dir) -> None:
    """Create the model repository and upload model/ (with its model card)."""
    api.create_repo(model_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=model_id,
        repo_type="model",
        commit_message="Upload fine-tuned DistilBERT ticket sorter",
    )
    print(f"Model: https://huggingface.co/{model_id}")


def publish_space(api: HfApi, space_id: str, model_id: str, space_dir) -> None:
    """Create the Space and upload space/ with the model id filled in."""
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / "space"
        shutil.copytree(space_dir, staged)
        app_file = staged / "app.py"
        app_file.write_text(
            app_file.read_text(encoding="utf-8").replace(PLACEHOLDER, model_id),
            encoding="utf-8",
        )
        api.create_repo(space_id, repo_type="space", space_sdk="gradio", exist_ok=True)
        api.upload_folder(
            folder_path=str(staged),
            repo_id=space_id,
            repo_type="space",
            commit_message="Upload Gradio app",
        )
    print(f"Space: https://huggingface.co/spaces/{space_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", required=True)
    parser.add_argument("--model-name", default="lakeshore-ticket-sorter")
    parser.add_argument("--space-name", default="lakeshore-ticket-sorter")
    parser.add_argument("--model-dir", default="model")
    parser.add_argument("--space-dir", default="space")
    parser.add_argument(
        "--with-space",
        action="store_true",
        help="also deploy the Gradio Space (needs an account that can run Spaces)",
    )
    args = parser.parse_args()

    api = HfApi()  # uses the login saved by `hf auth login`
    model_id = f"{args.username}/{args.model_name}"
    publish_model(api, model_id, args.model_dir)
    if args.with_space:
        space_id = f"{args.username}/{args.space_name}"
        publish_space(api, space_id, model_id, args.space_dir)
    else:
        print("Space skipped (use --with-space to deploy it).")


if __name__ == "__main__":
    main()
