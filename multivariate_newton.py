import numpy as np
from scipy.misc import derivative
import pdb
import numdifftools as nd
import jax
import jax.numpy as jnp

def f(x):
    return x**2


def optimize(x0, function):
    """
    Run Newton's method to minimize a function. 
    Parameters: 
    x0 = starting value 
    f = function 
    """
    
    iteration_number = 0
    if iteration_number == 0:
        x_t_1 = x0
        x_t = x_t_1 - jnp.squeeze(nd.Gradient(function)(x_t_1))/jax.hessian(function)(x_t_1)
    if jnp.absolute(x_t - x_t_1) < 0.0001:
        print(iteration_number, x_t)
    else:
        x_t_1 = x_t
        x_t = x_t_1 - jnp.squeeze(nd.Gradient(function)(x_t_1))/jax.hessian(function)(x_t_1)
        while jnp.absolute(x_t - x_t_1) > 0.0001:
            x_t_1 = x_t
            x_t = x_t_1 - jnp.squeeze(nd.Gradient(function)(x_t_1))/jax.hessian(function)(x_t_1)
            iteration_number += 1
    return (x_t, x_t_1, jnp.absolute(x_t - x_t_1), iteration_number)




x_val =jnp.array([1.0, 2.0, 3.0, 5.0])
optimize(x_val,f)

