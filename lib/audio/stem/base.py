from lib.s3_client import S3File
from typing import TypedDict, List, Optional

class Stems(TypedDict):
    bg: Optional[str]
    dialog: Optional[str]

class StemResult(TypedDict):
    stems: Stems
    s3_files: List[S3File]