"""Runs the whole study.
  python run_all.py            compile, test the theorems, redo tables and figures from the stored results (minutes)
  python run_all.py --cascades also repeat the collision cascades and the transition tables (about half an hour on four cores)
  python run_all.py --granular also repeat all granular simulations first (several hours on four cores)
Repeated granular bodies are new random realizations: they agree with the stored runs within the scatter among preparations."""
import os,sys,shutil,subprocess,glob
ROOT=os.path.dirname(os.path.abspath(__file__)); C=os.path.join(ROOT,'code'); R=os.path.join(ROOT,'results')
py=lambda *a: subprocess.check_call([sys.executable,*a],cwd=C)
def compile_():
    cc=os.environ.get('CC','gcc'); o=['-O3','-march=native','-ffast-math','-fopenmp']
    subprocess.check_call([cc,*o,'-o','rubble','rubble.c','-lm'],cwd=C); subprocess.check_call([cc,*o,'-shared','-fPIC','-o','libpot.so','pot.c','-lm'],cwd=C)
if __name__=='__main__':
    a=sys.argv[1:]; compile_()
    if '--granular' in a:
        scratch=os.environ.setdefault('RING_SCRATCH','/tmp'); py('campaign.py'); os.makedirs(os.path.join(R,'parcels'),exist_ok=True); shutil.copy(os.path.join(C,'granular_runs.jsonl'),os.path.join(R,'granular_runs.jsonl'))
        for f in glob.glob(os.path.join(scratch,'ring_runs','keep','*_t4.npz'))+glob.glob(os.path.join(scratch,'ring_runs','keep','*_t20.npz'))+glob.glob(os.path.join(scratch,'ring_runs','keep','*_pass*.npz')): shutil.copy(f,os.path.join(R,'parcels'))
    py('theorem_tests.py')
    if not os.path.isdir(os.path.join(R,'parcels')): sys.exit('Stored results are absent: tests finished. Use --granular to create them.')
    if '--cascades' in a or '--granular' in a: py('cascades.py'); py('cascades.py','--extended'); py('grammar.py')
    py('reproduce_tables.py'); py('figures.py')
