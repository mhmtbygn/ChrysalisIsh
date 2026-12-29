"""Draws all figures from the stored results into figures/. Names of single figures can be given as arguments."""
import os,sys,subprocess
C=os.path.join(os.path.dirname(os.path.abspath(__file__)),'code')
sys.exit(subprocess.call([sys.executable,'figures.py']+sys.argv[1:],cwd=C))
