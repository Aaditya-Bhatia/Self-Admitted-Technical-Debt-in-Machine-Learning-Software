import logging
from typing import List, Optional

import pandas as pd


logger = logging.getLogger(__name__)


class CommentParser:
    @staticmethod
    def parse(code: str) -> List[str]:
        comments = []
        in_multiline = False
        multiline_quotes = None
        multiline_buffer = []

        for line in code.split("\n"):
            stripped = line.lstrip()

            if not stripped:
                continue

            if in_multiline:
                multiline_buffer.append(stripped)

                if multiline_quotes in stripped:
                    in_multiline = False
                    comments.append(" ".join(multiline_buffer))
                    multiline_buffer = []

                continue

            if "#" in stripped:
                comment_text = stripped.split("#", 1)[1].strip()
                if comment_text:
                    comments.append(comment_text)

            if '"""' in stripped:
                count = stripped.count('"""')
                if count == 1:
                    in_multiline = True
                    multiline_quotes = '"""'
                    multiline_buffer = [stripped.split('"""')[-1]]
                elif count == 2:
                    comment_text = stripped.split('"""')[1].strip()
                    if comment_text:
                        comments.append(comment_text)

            elif "'''" in stripped:
                count = stripped.count("'''")
                if count == 1:
                    in_multiline = True
                    multiline_quotes = "'''"
                    multiline_buffer = [stripped.split("'''")[-1]]
                elif count == 2:
                    comment_text = stripped.split("'''")[1].strip()
                    if comment_text:
                        comments.append(comment_text)

        return comments

    @staticmethod
    def extract_from_file(file_path: str) -> pd.DataFrame:
        df = pd.DataFrame(columns=["text", "line_no", "is_multi", "file"])

        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                code = f.read()

            comments = CommentParser.parse(code)
            for i, comment in enumerate(comments):
                df = pd.concat([df, pd.DataFrame({
                    "text": [comment],
                    "line_no": [i],
                    "is_multi": [False],
                    "file": [file_path],
                })], ignore_index=True)

        except Exception as e:
            logger.warning(f"Failed to extract comments from {file_path}: {e}")

        return df


def extract_imports(code: str) -> List[str]:
    imports = []

    for line in code.split("\n"):
        stripped = line.strip()

        if stripped.startswith("import "):
            parts = stripped[7:].split(",")
            for part in parts:
                module = part.strip().split(" as ")[0].strip()
                if module:
                    imports.append(module)

        elif stripped.startswith("from "):
            parts = stripped.split(" import ")
            if len(parts) == 2:
                module = parts[0][5:].strip()
                if module:
                    imports.append(module)

    return list(set(imports))
