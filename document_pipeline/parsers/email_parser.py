"""
EML 邮件解析器：邮件头 + 正文 + 附件关联

提取发件人、收件人、主题、日期、正文，
附件关联到邮件 chunk。
"""

import os
from email import policy
from email.parser import BytesParser

from ..base import BaseParser, ParsedContent


class EmailParser(BaseParser):
    """EML 邮件文件解析器"""

    @property
    def supported_formats(self) -> list[str]:
        return ["eml", "mht", "msg"]

    def parse(self, file_path: str) -> list[ParsedContent]:
        file_name = os.path.basename(file_path)

        with open(file_path, "rb") as f:
            msg = BytesParser(policy=policy.default).parse(f)

        # 邮件头
        subject = msg.get("Subject", "(无主题)")
        sender = msg.get("From", "未知")
        recipients = msg.get("To", "未知")
        date = msg.get("Date", "未知")

        # 正文提取
        body_parts = []
        attachments: list[str] = []

        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                disposition = str(part.get("Content-Disposition", ""))

                if "attachment" in disposition:
                    fname = part.get_filename() or "unnamed"
                    attachments.append(fname)
                elif content_type in ("text/plain", "text/html"):
                    try:
                        payload = part.get_content()
                        if payload:
                            body_parts.append(str(payload))
                    except Exception:
                        pass
        else:
            body_parts.append(str(msg.get_content()))

        body = "\n".join(body_parts)[:5000]  # 截断过长的正文

        # 构建 chunk
        header = (
            f"主题: {subject}\n"
            f"发件人: {sender}\n"
            f"收件人: {recipients}\n"
            f"日期: {date}\n"
        )
        if attachments:
            header += f"附件: {', '.join(attachments)}\n"

        text = f"[邮件]\n{header}\n---\n{body}"

        return [ParsedContent(
            text=text,
            metadata={
                "source": file_name,
                "type": "email",
                "subject": subject,
                "from": sender,
                "to": recipients,
                "date": date,
                "has_attachments": len(attachments) > 0,
                "attachments": attachments,
            },
            raw_type="email",
        )]
