// OpenCL C port of vanGenuchten-cuda/main.cu

#pragma OPENCL EXTENSION cl_khr_fp64 : enable

// constants (see ../vanGenuchten-cuda/reference.h)
__constant double alpha   = 0.02;
__constant double theta_S = 0.45;
__constant double theta_R = 0.1;
__constant double n       = 1.8;

__kernel
void vanGenuchten(
  __global const double *restrict Ksat,
  __global const double *restrict psi,
  __global       double *restrict C,
  __global       double *restrict theta,
  __global       double *restrict K,
  const int size)
{
  double Se, _theta, _psi, lambda, m, t;

  int i = get_global_id(0);
  if (i < size)
  {
    lambda = n - 1.0;
    m = lambda/n;

    // Compute the volumetric moisture content [eqn 21]
    _psi = psi[i] * 100.0;
    if ( _psi < 0.0 )
      _theta = (theta_S - theta_R) / pow(1.0 + pow((alpha*(-_psi)),n), m) + theta_R;
    else
      _theta = theta_S;

    theta[i] = _theta;

    // Compute the effective saturation [eqn 2]
    Se = (_theta - theta_R)/(theta_S - theta_R);

    // Compute the hydraulic conductivity [eqn 8]
    t = 1.0 - pow(1.0-pow(Se,1.0/m), m);
    K[i] = Ksat[i] * sqrt(Se) * t * t;

  // Compute the specific moisture storage derivative of eqn (21).
  // So we have to calculate C = d(theta)/dh. Then the unit is converted into [1/m].
  if (_psi < 0.0)
    C[i] = 100.0 * alpha * n * (1.0/n-1.0)*pow(alpha*fabs(_psi), n-1.0)
      * (theta_R-theta_S) * pow(pow(alpha*fabs(_psi), n)+1.0, 1.0/n-2.0);
  else
    C[i] = 0.0;
  }
}
