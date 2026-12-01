import sys
from pathlib import Path

# Lets tests import the package as FraudInvestigationAgents from the Telus folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
