"""Run unchanged physical builder with local frozen source dependencies.

No historical Jupyter or capstone reads are required. An output directory can
be chosen for replay, preserving existing physical capability/result bytes.
"""
from pathlib import Path
import sys,importlib.util,argparse
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('depth',type=int,choices=[3,4]);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--side',choices=['su2_3','su3_2'],action='append');a=p.parse_args()
    sys.path.insert(0,str(ROOT/'source_dependencies'))
    import compression_v2  # Cache the local module before unchanged builder imports it.
    spec=importlib.util.spec_from_file_location('_original_crown_physical_builder',ROOT/'build_grade3_physical.py')
    builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
    assert builder.CP is compression_v2.CP
    builder.ROOT=a.output.resolve();builder.ROOT.mkdir(parents=True,exist_ok=True)
    sys.argv=[str(ROOT/'build_grade3_physical.py'),str(a.depth)]+(a.side or ['su2_3','su3_2'])
    builder.main()
if __name__=='__main__':main()
