"""Load and parse the UCI Phishing Websites ARFF dataset."""

from pathlib import Path

import pandas as pd

FEATURE_NAMES = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "SSLfinal_State",
    "Domain_registeration_length",
    "Favicon",
    "port",
    "HTTPS_token",
    "Request_URL",
    "URL_of_Anchor",
    "Links_in_tags",
    "SFH",
    "Submitting_to_email",
    "Abnormal_URL",
    "Redirect",
    "on_mouseover",
    "RightClick",
    "popUpWidnow",
    "Iframe",
    "age_of_domain",
    "DNSRecord",
    "web_traffic",
    "Page_Rank",
    "Google_Index",
    "Links_pointing_to_page",
    "Statistical_report",
]

TARGET_NAME = "Result"


def load_phishing_arff(path) -> pd.DataFrame:
    """Parse the UCI ARFF file into a DataFrame with integer-coded features."""
    path = Path(path)
    rows: list[list[int]] = []

    with path.open() as handle:
        in_data = False
        for line in handle:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            if line.lower() == "@data":
                in_data = True
                continue
            if in_data:
                rows.append([int(value) for value in line.split(",")])

    frame = pd.DataFrame(rows, columns=FEATURE_NAMES + [TARGET_NAME])
    # Map target: phishing (-1) -> 1, legitimate (1) -> 0
    frame["is_phishing"] = (frame[TARGET_NAME] == -1).astype(int)
    return frame
