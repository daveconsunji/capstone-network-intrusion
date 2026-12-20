"""Shared settings for the CICIoT2023 network-intrusion capstone."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("CICIOT_RAW", Path(__file__).resolve().parents[1] / "data" / "raw" / "CICIOT23"))
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"
MODEL_DIR = ROOT / "models"
SEED = 42
TRAIN_FRAC = 0.20          # stratified share of the 5.49M training rows used for development

# Constant in the data, or an exact duplicate of another column -> removed in cleaning
CONSTANT_COLS = ["cwr_flag_number", "Telnet", "SMTP", "IRC"]
DUPLICATE_COLS = ["Srate"]                          # identical to Rate in every row

# Attack-family grouping (follows the seven categories in the CICIoT2023 paper)
FAMILY = {
    "BenignTraffic": "Benign",
    "DictionaryBruteForce": "BruteForce",
    "MITM-ArpSpoofing": "Spoofing", "DNS_Spoofing": "Spoofing",
    "Recon-HostDiscovery": "Recon", "Recon-OSScan": "Recon", "Recon-PortScan": "Recon",
    "Recon-PingSweep": "Recon", "VulnerabilityScan": "Recon",
    "SqlInjection": "Web", "CommandInjection": "Web", "XSS": "Web", "BrowserHijacking": "Web",
    "Backdoor_Malware": "Web", "Uploading_Attack": "Web",
    "Mirai-greeth_flood": "Mirai", "Mirai-udpplain": "Mirai", "Mirai-greip_flood": "Mirai",
    "DoS-UDP_Flood": "DoS", "DoS-TCP_Flood": "DoS", "DoS-SYN_Flood": "DoS", "DoS-HTTP_Flood": "DoS",
}
def family_of(label: str) -> str:
    return FAMILY.get(label, "DDoS")               # every remaining label is a DDoS variant
