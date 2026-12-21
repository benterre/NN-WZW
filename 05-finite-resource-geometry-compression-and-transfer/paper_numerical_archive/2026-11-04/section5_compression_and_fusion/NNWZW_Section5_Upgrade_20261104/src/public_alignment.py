"""Learner-safe combinatorics: imports no fusion backend, target tensor or map."""
import itertools

def infer_map(target_metadata,source_metadata):
 rank=source_metadata['N']
 index={tuple(p):i for i,p in enumerate(source_metadata['parts'])}
 orbit_of={i:a for a,ids in enumerate(source_metadata['orbits']) for i in ids}
 images=[]
 for orb in target_metadata['orbits']:
  hits=set()
  for i in orb:
   p=target_metadata['parts'][i]
   tr=[sum(int(r>=j) for r in p) for j in range(1,rank+1)]
   canonical=tuple(x-tr[-1] for x in tr[:-1])
   hits.add(orbit_of[index[canonical]])
  if len(hits)!=1:raise ValueError('transpose not well defined on public orbit metadata')
  images.append(hits.pop())
 if len(set(images))!=len(images):raise ValueError('public map not bijective')
 return tuple(images)

def map_triple(k,t):return tuple(k[x] for x in t)
def multiset(t):return tuple(sorted(t))
def mask_consistent_maps(source_visible,target_visible,q):
 """Reveal how much the mask alone identifies, without any fusion labels."""
 src={multiset(u) for u in source_visible};tgt={multiset(u) for u in target_visible}
 return [p for p in itertools.permutations(range(q)) if {multiset(map_triple(p,t)) for t in tgt}==src]
