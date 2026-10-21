from itertools import product
import numpy as np
from conditional_noise import calculate


def test_hoeffding_joint_complex_kernels_and_diagonals():
    kernels=np.array([[1+2j,-.3+.2j,.7-1j],[.2+.4j,-.1+2j,1-.3j],[-.4+.1j,.5-.2j,.1+.8j]])
    probability=np.array([.2,.3,.5]);a=.7+.2j;b=-.4+.1j
    for L in (1,2,3,4):
        values=[];weights=[]
        for indices in product(range(3),repeat=L):
            s,g,h=kernels[:,indices].mean(axis=1)
            values.append(a*s+b*(g*g+h*h));weights.append(np.prod(probability[list(indices)]))
        values=np.array(values);weights=np.array(weights)
        mean=weights@values;x=np.c_[values.real,values.imag]-[mean.real,mean.imag]
        covariance=np.einsum('n,ni,nj->ij',weights,x,x)
        result,_=calculate(kernels,probability*3,a,b,L)
        np.testing.assert_allclose(result['mean'],[mean.real,mean.imag],atol=1e-14)
        np.testing.assert_allclose(result['covariance'],covariance,rtol=1e-13,atol=1e-14)


def test_conditioned_diagonal_is_not_product_of_conditional_means():
    kernels=np.array([[1+.2j,-.3+.2j,.7-1j],[.2+.4j,-.1+2j,1-.3j],[-.4+.1j,.5-.2j,.1+.8j]])
    diagonal=np.array([.3+.5j,-.7+.1j,1.2-.3j]);p=np.array([.2,.3,.5]);a=.7+.2j;b=-.4+.1j
    for L in (1,2,3):
        values=[];probability=[]
        for indices in product(range(3),repeat=L):
            s,g,h=kernels[:,indices];q=diagonal[list(indices)]
            values.append(a*s.mean()+b*(g.mean()**2+h.mean()**2+(q-g*g-h*h).sum()/L**2))
            probability.append(np.prod(p[list(indices)]))
        values=np.array(values);probability=np.array(probability);mean=probability@values
        x=np.c_[values.real,values.imag]-[mean.real,mean.imag]
        covariance=np.einsum('n,ni,nj->ij',probability,x,x)
        anchor=np.r_[kernels@p,diagonal@p]
        result,_=calculate(kernels,3*p,a,b,L,anchor,diagonal=diagonal)
        np.testing.assert_allclose(result['covariance'],covariance,rtol=1e-13,atol=1e-14)
        np.testing.assert_allclose(result['mean'],[mean.real,mean.imag],atol=1e-14)
