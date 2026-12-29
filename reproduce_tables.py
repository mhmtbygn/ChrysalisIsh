"""Recalculates all tables and quoted values from the stored results (about one minute)."""
import os,sys,subprocess
C=os.path.join(os.path.dirname(os.path.abspath(__file__)),'code')
sys.exit(subprocess.call([sys.executable,'reproduce_tables.py'],cwd=C))
