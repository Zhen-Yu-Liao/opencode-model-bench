"""Questions with images: the picture parts of a chat message."""
import base64
from pathlib import Path


def chat_prompt(q):
    """The prompt as text, or for a question with images as one user message of text and image parts."""
    if not q.get("images"):
        return q["prompt"]
    parts, rest = [], q["prompt"]
    for n, image in enumerate(q["images"], 1):
        head, mark, tail = rest.partition(f"<image {n}>")
        if not mark:
            raise ValueError(f"{q['uid']}: the prompt has no <image {n}>")
        blob = base64.b64encode(Path(image["path"]).read_bytes()).decode()
        kind = "png" if image["file"].endswith(".png") else "jpeg"
        parts += [{"type": "text", "text": head}] if head.strip() else []
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/{kind};base64,{blob}"}})
        rest = tail
    parts += [{"type": "text", "text": rest}] if rest.strip() else []
    return [{"role": "user", "content": parts}]
