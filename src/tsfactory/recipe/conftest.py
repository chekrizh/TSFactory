import os

# Dev tests never use the person's member cache (<tsf home>/cache/members): a test that wants one names its folder
os.environ.setdefault("TSF_MEMBER_CACHE", "off")
os.environ.setdefault("TSF_CACHE_FREE_GB", "0")  # a test's own cache is written on a nearly full disk too
