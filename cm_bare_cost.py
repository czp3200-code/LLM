"""Analytical work counter for FP32 neural training, separate from measured seconds."""
import math

def stats(c,period,steps):
    d,v,f,t,l=[c[k] for k in ('d','vocab','ff','seq','layers')]
    if c['kind']=='base':
        kv=d*c['kv']//c['heads']
        matrices=[(d,d),(d,kv),(d,kv),(d,d),(d,f),(d,f),(d,f)]
        dim=d
        params=2*v*d+d+l*(2*d+sum(m*n for m,n in matrices))
    else:
        dim=c['mix']
        matrices=([(d,3*dim),(dim,d)] if dim else [])+([(d,f),(f,d)] if f else [])
        params=2*v*d+d+v+l*(d*(1+int(dim>0))+sum(m*n for m,n in matrices))
    # Causal triangular attention, forward+backward GEMMs. Does not count layernorm, embedding gather or optimizer.
    proj=6*(v*d+l*sum(m*n for m,n in matrices))
    tri=6*l*dim*(t+1)
    budget=steps*c['micro']*c['accum']*t
    spectral=0
    if period:
        for w,h in matrices:
            a,b=sorted((w,h))
            # XX^T, A^2, BX once per iteration. 5 Newton-Schulz iterations every period.
            spectral+=(4*a*a*b+2*a**3)*5*l*math.ceil(steps/period)
    return dict(params=params,tokens=budget,linear_per_token=proj,attention_per_token=tri,
                training_matmul=(proj+tri)*budget,ns_matmul=spectral,combined_matmul=(proj+tri)*budget+spectral)

def exposure70():
    import json
    from pathlib import Path
    z=json.loads(Path('cfg/cm-70b.json').read_text())
    records=[]
    for route in ('dense','conditional'):
        c=z[route];d=c['d'];h=c['heads'];k=c['kv'];b=d*k//h
        full=c['layers'];moe=route=='conditional'
        for number in [full//2,full]:
            shapes=[]
            for j in range(number):
                shapes.extend([(d,d),(d,b),(d,b),(d,d)])
                if moe and j%c['period']!=c['dense_offset']:
                    shapes.extend([(d,c['expert_ff'])]*(3*(c['experts']+c['shared'])))
                else:shapes.extend([(d,c['ff'])]*3)
            # Output head, embeddings and router remain on AdamW. Count a single logical optimizer update.
            elems=sum(m*n for m,n in shapes)
            ns=sum(5*(4*min(m,n)**2*max(m,n)+2*min(m,n)**3) for m,n in shapes)
            records.append(dict(stack=route,layers=number,matrices=len(shapes),switched_elements=elems,
                  ns_per_step=ns,avoided_second_moment_B=4*elems,
                  max_FP32_gram_B=max(4*min(m,n)**2 for m,n in shapes),
                  max_full_matrix_B=max(4*m*n for m,n in shapes)))
    return dict(hardware_accepted=False,booked_multiplier=1.,scope='ideal single global update, five polar iterations',items=records)
