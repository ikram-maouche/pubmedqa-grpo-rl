"""Push the merged model in final_model/ to the Hugging Face Hub.

Usage:  hf auth login   (once)   then   python push_to_hub.py [repo-name]
"""
import sys

from huggingface_hub import HfApi

name = sys.argv[1] if len(sys.argv) > 1 else "pubmedqa-qwen2.5-0.5b-grpo"
api = HfApi()
repo_id = f"{api.whoami()['name']}/{name}"
api.create_repo(repo_id, exist_ok=True)
api.upload_folder(folder_path="final_model", repo_id=repo_id, commit_message="GRPO-trained PubMedQA model")
print("https://huggingface.co/" + repo_id)
