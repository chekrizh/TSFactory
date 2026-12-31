import os

# Dev tests never use the person's member cache (<tsf home>/cache/members): a test that wants one names its folder
os.environ.setdefault("TSF_MEMBER_CACHE", "off")
