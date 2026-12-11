"""Isolated adapter: only historical dependency constants are rebound.
Invoked by the scheduler after validating complete predecessor receipts.
Original source bytes and all numerical/protocol guards are retained.
"""
import importlib
import sys
from pathlib import Path
from .report import load, require
from .portable import STATE, ORDER, actual_links, check_receipts, manifest_path, arguments
from .workflow import STAGES, verify_sources


def bind(stage,links,import_module=importlib.import_module):
    changes={}
    def set_pin(module,name,old,new):
        obj=import_module(module);require(getattr(obj,name)==old,'unexpected original binding '+module+'.'+name)
        setattr(obj,name,new);changes[module+'.'+name]={'original':old,'fresh':new}
    if ORDER.index(stage)>=ORDER.index('prospective'):
        set_pin('mnsd_prospective70','OLD_MANIFEST','8d4c973802811db485d25134507d365d605935ebf843fecc1b522bf343d20c46',links['nested_manifest'])
        set_pin('mnsd_prospective70','TRAIN_SHA','bb07189295c9179af2aecac823358f1e278531360c46bef94ba1a0fca8a9d2a4',links['boundary'])
    old='234803649f9f9524a861d1e29c25d2e3373bf3ea754c383ca7e04d25fb10aa3b'
    if stage=='gram':set_pin('mnsd_gram_audit','EXPECTED',old,links['prospective_manifest'])
    if stage in ('representation-fiber','representation-neutral','behavior-cached','behavior-matched','optimization'):
        set_pin('mnsd_repbenchmark71','EXPECTED',old,links['prospective_manifest'])
        set_pin('mnsd_repbenchmark71','SOURCE_SUMMARY','8aa1f86685569f9802aa6662dbeaf149b0e67da6b09688f6d808cde1f9a9465f',links['prospective'])
    if stage in ('behavior-cached','behavior-matched','optimization'):
        set_pin('mnsd_behavior72','SOURCE71','6ea6c16bc8052dbfdfaa22e957b939fa6a5403c2749a357e12d324cfa5222ad7',links['representation-neutral'])
    if stage=='optimization':
        set_pin('mnsd_socp_pilot','V71_SHA','6ea6c16bc8052dbfdfaa22e957b939fa6a5403c2749a357e12d324cfa5222ad7',links['representation-neutral'])
        set_pin('mnsd_socp_pilot','V72_SHA','bf24391b7fcb0ded6e810f60fa307ab75c6087f8520b33584d514375340ecd7d',links['behavior-matched'])
    return changes


def main():
    root,w=map(Path,sys.argv[1:3]);stage=sys.argv[3];args=sys.argv[4:];require(not sys.flags.optimize,'assertions must be enabled')
    require(Path.cwd()==w.resolve(),'worker cwd');state=load(w/STATE);verify_sources(root);check_receipts(root,w,state,check_files=False)
    require(state['inflight']==stage and len(state['completed'])==ORDER.index(stage),'worker stage not authorized')
    require(args==arguments(w,stage),'unexpected worker arguments');sys.path.insert(0,str(w))
    changes=bind(stage,actual_links(w));print('Dependency bindings:',changes,flush=True)
    name=STAGES[stage][0];module=importlib.import_module(name[:-3]);require(Path(module.__file__).resolve()==w/name,'unexpected kernel module path');sys.argv=[name,*args];module.main()

if __name__=='__main__':main()
