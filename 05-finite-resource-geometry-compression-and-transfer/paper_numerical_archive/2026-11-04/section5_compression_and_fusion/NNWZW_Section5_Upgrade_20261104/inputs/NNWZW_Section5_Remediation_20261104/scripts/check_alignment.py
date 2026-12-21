from common import *
import math,random,csv
OUT=BASE/'corrected';t0=time.time();cpu=time.process_time();results=[];curves=[]
old=list(csv.DictReader((ORIGINAL/'campaigns/level_rank_alignment_atlas_v1/random_calibration_curves.csv').open()))
for label,L,R in A.PAIRS:
 p=G.load_pair(label,L,R);q=p['Q'];tri=p['TRI'];an=G.analyse(p['ML'],p['MR'],q);D=an['D'];n=len(tri)
 # Independent integer-bitset hitting set proof for the actual, true-specific minimum.
 masks=[sum(int(D[i,j])<<i for i in range(len(D))) for j in range(n)];full=(1<<len(D))-1;proof=[];witness=None
 for m in range(an['m_star']+1):
  successes=[];tested=0
  for combo in itertools.combinations(range(n),m):
   hit=0
   for j in combo:hit|=masks[j]
   tested+=1
   if hit==full:successes.append(combo)
  proof.append({'size':m,'subsets_tested':tested,'successful_sets':len(successes)})
  if successes:witness=[tri[i] for i in successes[0]];break
 assert len(witness)==an['m_star']
 # Globally separating query design, derived ONLY from source tensor predictions.
 keys=an['keys'];H=np.array([p['MR'][np.ix_(k,k,k)].reshape(-1) for k in keys]);rows=np.array([H[i]!=H[j] for i in range(len(keys)) for j in range(i+1,len(keys))]);cols=G.greedy_cols(rows) if len(rows) else []
 assert len({tuple(h[cols]) for h in H})==len(keys)
 # Old random experiment is nonadaptive uniform subsets WITHOUT replacement,
 # conditioned on the canonical true alignment, not averaged over alignments.
 rng=random.Random(A.MC_SEED+q);m95=None;paircurve=[]
 for m in range(n+1):
  N=math.comb(n,m);exact=N<=A.EXACT_LIMIT;tot=N if exact else A.MC_SAMPLES
  combos=itertools.combinations(range(n),m) if exact else (rng.sample(range(n),m) for _ in range(tot))
  hits=0
  for combo in combos:
   union=0
   for j in combo:union|=masks[j]
   hits+=union==full
  prob=hits/tot;half=0 if exact else 1.96*math.sqrt(prob*(1-prob)/tot);lo=max(0,prob-half)
  row={'pair':label,'m':m,'mode':'exact' if exact else 'monte_carlo','samples':tot,'p_exact_alignment':prob,'lower95_normal':lo};paircurve.append(row);curves.append(row)
  if m95 is None and lo>=.95:m95=m
  if prob>=.999 and m>=an['m_star']+2:break
 saved=[r for r in old if r.get('pair')==label];comp=[]
 for r in saved:
  rr=next((x for x in paircurve if x['m']==int(r['m'])),None)
  if rr:comp.append(abs(rr['p_exact_alignment']-float(r['p_exact_alignment'])))
 results.append({'pair':label,'Q':q,'automorphisms_source':an['autR'],'automorphisms_target':an['autL'],'classes':len(keys),'class_keys':keys,'action':'postcomposition pi -> aut_source o pi','true_alignment':p['theta'],'m_true_specific':an['m_star'],'minimum_witness':witness,'exhaustive_minimality':proof,'old_greedy_witness':[tri[i] for i in an['greedy']],'old_greedy_size':len(an['greedy']),'old_greedy_objective':'hit largest count of remaining wrong-vs-TRUE disagreement sets; tie lex first triple; requires full target labels before querying','old_greedy_cannot_claim_budget_only_access':True,'random95_recomputed':m95,'saved_random_probability_max_difference':max(comp) if comp else None,'random_protocol':'all ordered triples; subsets without replacement uniform; fixed canonical true alignment; no adaptivity; MC seed20260808+Q,20000 draws when choose(T,m)>400000; first m with lower normal95 bound >=.95; no all-alignment or worst-case guarantee','source_only_global_fixed_greedy_witness':[tri[i] for i in cols],'source_only_global_query_count':len(cols),'source_only_global_objective':'greedily separate maximum remaining pairs of source-induced candidate tensors, lex-first query tie; independent of target answers','global_optimality':'NOT_CLAIMED','capacity':{'channels':2*L[0]*L[1],'currents':[L[0]**2-1,R[0]**2-1],'bilinear_multiplications':[L[0]**2*L[1],R[0]**2*R[1]],'integrable_sectors':[len(p['left'].parts),len(p['right'].parts)]}})
 print(label,'m_true',an['m_star'],'random95',m95,'global_greedy',len(cols),flush=True)
write(OUT/'alignment_checks.json',results);write(OUT/'random_alignment_curves.json',curves);write(OUT/'alignment_timing.json',{'wall_seconds':time.time()-t0,'cpu_seconds':time.process_time()-cpu})
