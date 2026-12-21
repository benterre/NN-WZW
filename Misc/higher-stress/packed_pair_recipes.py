"""The existing pair-feature recipe with integer-packed convolution keys.

This is an exact storage/arithmetic optimization. Elementary Fourier factors,
phase rules and radial symbols still come from shared_coefficients. A pair's
Fourier coefficients are Gaussian integers; unsupported inputs use the original
routine. The compiled block cache makes another large recipe cache redundant.
"""
from collections import defaultdict
import shared_coefficients as core

reference_recipe = core.feature_recipe.__wrapped__


def feature_recipe(atoms, insertions, ghost_convention="draft", scalar_phases="shared"):
    groups=defaultdict(list);power=0;ghost_count=0
    for kind,group,derivative,slot in atoms:
        groups[group].append((kind,derivative,slot))
        power+=derivative+int(kind=="s");ghost_count+=kind!="s"
    power+=ghost_count//2
    if not groups or any(len(pattern)!=2 for pattern in groups.values()):
        return reference_recipe(atoms,insertions,ghost_convention,scalar_phases)
    # Every local pair shifts a coordinate by at most two. The offset keeps
    # all intermediate digits nonnegative, so integer addition exactly
    # replaces tuple-wise charge/wave addition, without carries leaving range.
    pairs=len(groups);offset=2*pairs;base=4*pairs+1
    strides=[base**i for i in range(insertions+1)]
    initial=offset*sum(strides)
    locals=[]
    for pattern in groups.values():
        local=core._group_fourier(tuple(sorted(pattern)),insertions,ghost_convention,scalar_phases)
        if not local:return {}
        rows=[]
        for (charge,wave),(real,imag) in local.items():
            if real.denominator!=1 or imag.denominator!=1 or abs(charge)>2 or any(abs(v)>2 for v in wave):
                return reference_recipe(atoms,insertions,ghost_convention,scalar_phases)
            delta=charge+sum(value*stride for value,stride in zip(wave,strides[1:]))
            rows.append((delta,int(real),int(imag)))
        locals.append(rows)
    combined={initial:(1,0)}
    for local in locals:
        updated={}
        # Preserve exactly the reference insertion order, including keys that
        # cancel and later reappear within this convolution stage.
        for key,(ar,ai) in combined.items():
            for delta,br,bi in local:
                target=key+delta
                if bi==0:
                    real,imag=(ar,ai) if br==1 else (-ar,-ai) if br==-1 else (ar*br,ai*br)
                elif br==0:
                    real,imag=(-ai,ar) if bi==1 else (ai,-ar) if bi==-1 else (-ai*bi,ar*bi)
                else:real,imag=ar*br-ai*bi,ar*bi+ai*br
                old=updated.get(target)
                updated[target]=(real,imag) if old is None else (old[0]+real,old[1]+imag)
        combined={key:value for key,value in updated.items() if value!=(0,0)}
    out={};rotation=power%4
    for key,(real,imag) in combined.items():
        if key%base-offset:continue
        tail=key//base;wave=[]
        for _ in range(insertions):
            wave.append(tail%base-offset);tail//=base
        wave=tuple(wave)
        if not any(wave) and power>0:continue
        if rotation==1:real,imag=-imag,real
        elif rotation==2:real,imag=-real,-imag
        elif rotation==3:real,imag=imag,-real
        if next((v for v in wave if v),1)<0:
            wave=tuple(-v for v in wave)
            if power%2:real,imag=-real,-imag
        core._add_term(out,(len(atoms)//2,power,wave),(core.F(real),core.F(imag)))
    return {key:value for key,value in out.items() if value!=core.ZERO}
