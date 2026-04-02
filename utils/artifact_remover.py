import numpy as np
from scipy.signal import butter, lfilter, resample_poly
import torch
from scipy.ndimage import uniform_filter1d


class PASTd:
   """
   Projection Approximation Subspace Tracking with deflation (PASTd).


   B. Yang, "Projection Approximation Subspace Tracking," IEEE Trans.
   Signal Process., vol. 43, no. 1, pp. 95–107, Jan. 1995.


   Tracks the rank-k signal subspace by processing each basis vector
   sequentially with deflation, making it cheaper per sample than
   batch SVD.  The interface matches MCC_OPAST so the two trackers
   are interchangeable in the main processing loop.
   """


   def __init__(self, n_channels, remove_k, beta=0.99, reorth_interval=100):
       """
       Args:
           n_channels (int): Dimension of input vector x (C).
           remove_k (int): Rank of the subspace to track (k).
           beta (float): Forgetting factor (0 < beta <= 1).
                         Closer to 1 = longer memory / slower tracking.
           reorth_interval (int): Re-orthogonalise W every this many steps
                                  to prevent numerical drift.
       """
       self.n = n_channels
       self.k = remove_k
       self.beta = beta
       self.reorth_interval = reorth_interval
       self.t = 0


       # Basis matrix W: columns are the k tracked basis vectors, shape (n, k)
       self.W = np.eye(n_channels, remove_k)


       # Running power estimate d[j] for each component (denominator in PAST update)
       self.d = np.ones(remove_k)


   def warm_start(self, X_init):
       """
       Initialise W and d from the leading k left singular vectors of X_init.


       Args:
           X_init (np.ndarray): Shape (n_channels, n_timepoints).
       """
       U, S, _ = np.linalg.svd(X_init, full_matrices=False)
       self.W = U[:, :self.k]
       # Initialise d from per-component variance of the warm-start data
       N = X_init.shape[1]
       self.d = (S[:self.k] ** 2) / max(N, 1)


   def update(self, x):
       """
       Update the subspace estimate with a new sample x and return the
       projection coefficients y such that W @ y approximates the artifact.


       The deflation loop processes each basis vector sequentially:
           y_j   = W_j^T * x_tilde          (projection)
           e_j   = x_tilde - W_j * y_j      (residual = deflated signal)
           d_j   = beta*d_j + y_j^2          (running power)
           W_j  += e_j * y_j / d_j           (PAST gradient step)
           W_j   = W_j / ||W_j||             (unit-norm normalisation)
           x_tilde = e_j                     (deflation for next component)


       The cleaned signal equals  x - W @ y  (same formula as MCC_OPAST).


       Args:
           x (np.ndarray): Input vector, shape (n_channels,).


       Returns:
           y (np.ndarray): Projection coefficients, shape (k,).
       """
       x = x.ravel()
       x_tilde = x.copy()
       y = np.zeros(self.k)


       for j in range(self.k):
           w_j = self.W[:, j]


           # Project deflated signal onto j-th basis vector
           y_j = w_j @ x_tilde
           y[j] = y_j


           # Residual after removing j-th component
           e_j = x_tilde - w_j * y_j


           # PAST update of running power and basis vector
           self.d[j] = self.beta * self.d[j] + y_j ** 2
           if self.d[j] != 0:
               self.W[:, j] = w_j + e_j * (y_j / self.d[j])
               # Normalise to unit length
               norm_w = np.linalg.norm(self.W[:, j])
               if norm_w > 0:
                   self.W[:, j] /= norm_w


           # Deflation: pass residual to next component
           x_tilde = e_j


       # Periodic re-orthogonalisation for numerical stability
       self.t += 1
       if self.t % self.reorth_interval == 0:
           Q, _ = np.linalg.qr(self.W)
           self.W = Q


       return y


   def get_components(self):
       """Returns the current subspace basis W, shape (n_channels, k)."""
       return self.W


class IEEGArtifactRemover:
   def __init__(
           self,
           num_stim_channel: int = 1,
           flag_only_stim_period: bool = True, # Useless, since we are considering the entire clip
           flag_rls_before_svd: bool = False,
           flag_rls_after_svd: bool = False,
           apply_LPF_before_PAST: bool = True,
           LPF_order: int = 5,
           LPF_cutoff: int = 500,
           tracker_type: str ="PASTd",
           beta_test: int = 1,
           reorth_interval_test: float = 1e10,
           sigma_test: float = 10.0,
           sampling_rate: int = 10240,
           rls_M: int = 4,
           rls_w: float = 1e-2
   ):
       self.remove_k = num_stim_channel
       self.flag_only_stim_period = flag_only_stim_period
       self.flag_rls_before_svd = flag_rls_before_svd
       self.flag_rls_after_svd = flag_rls_after_svd
       self.apply_LPF_before_PAST = apply_LPF_before_PAST
       self.LPF_order = LPF_order
       self.LPF_cutoff = LPF_cutoff
       self.tracker_type = tracker_type
       self.beta_test = beta_test
       self.reorth_interval_test = reorth_interval_test
       self.sigma_test = sigma_test
       self.sampling_rate = sampling_rate
       self.rls_M = rls_M
       self.rls_w = rls_w




   def _take_derivative_along_time_3D(self, X, order=1):
       # assume 3D input: (samples, channels, timepoints)
       for _ in range(order):
           # Current step (t) minus previous step (t-1)
           # Corresponds to X[:, :, 1:] - X[:, :, :-1]
           X_derivative = X[:, :, 1:] - X[:, :, :-1] # can use torch.diff(X, n=1, dim=2) as well
          
       return X_derivative
  


   def _butter_lowpass(self, cutoff, fs, order=5):
       # Normalize the frequency (Nyquist frequency is half the sampling rate)
       nyq = 0.5 * fs
       normal_cutoff = cutoff / nyq
       # Get the recursive coefficients
       b, a = butter(order, normal_cutoff, btype='low', analog=False)
       return b, a


   def _apply_filter(self, data, cutoff, fs, order=5):
       b, a = self._butter_lowpass(cutoff, fs, order=order)
       y = lfilter(b, a, data)
       return y
  
   def _normalize_data(self,signal):
       signal = (signal - np.mean(signal, axis = -1, keepdims=True)) / (np.std(signal, axis = -1, keepdims=True))
       return signal
  
   def _normalize_mean(self, signal):
       signal = signal - np.mean(signal, axis=-1, keepdims=True)
       return signal
  
   def _simplified_RLS_given_target_freq(self, x, fs, M, W, f_target):
       """
       Simplified RLS interference cancellation at a known fixed frequency.


       Stripped-down version of remove_pli() with the frequency estimator removed.
       The target frequency is supplied directly, so no bandpass pre-filter, lattice
       filter, or forgetting-factor scheduling is needed.


       Parameters
       ----------
       x : array_like, shape (N,) or (n_channels, N)
           Input (contaminated) signal.  A 1-D array is treated as single-channel
           and the output will also be 1-D.  A 2-D array (channels × samples) is
           processed with a shared oscillator but per-channel RLS coefficients.
       fs : float
           Sample rate in Hz.
       M : int
           Number of harmonics to cancel (fundamental + M-1 overtones).
       W : float or array_like
           Settling time of the amplitude/phase estimator in seconds.
           Scalar → same value for all M harmonics; length-M array → per-harmonic.
       f_target : float
           Known target frequency in Hz (e.g. stimulation rate).


       Returns
       -------
       s : ndarray
           Output (clean) signal, same shape as x.
       """
       x = np.asarray(x, dtype=float)
       single_channel = x.ndim == 1
       if single_channel:
           x = x[np.newaxis, :]   # (1, N)
       Cnum, N = x.shape


       # Remove mean per channel
       x = x - x.mean(axis=1, keepdims=True)


       # Fixed kappa_f = cos(2*pi*f_target/fs) — no estimation needed
       kappa_f = np.cos(2 * np.pi * f_target / fs)


       # Precompute kappa_k (fixed throughout — cos(k*w) for k=1..M)
       kappa_k = np.zeros(M + 2)
       kappa_k[1] = 1.0
       kappa_k[0] = kappa_f
       for k in range(M):
           kappa_k[k + 2] = 2 * kappa_f * kappa_k[k + 1] - kappa_k[k]


       # Phase/amplitude estimator forgetting factor
       W_arr = np.atleast_1d(np.asarray(W, dtype=float))
       lambda_a = np.exp(np.log(0.05) / (W_arr[0] * fs + 1))
       if lambda_a.size == 1:
           lambda_a = lambda_a * np.ones(M)


       # Initialise oscillator states
       u_kp = np.ones(M)
       u_k = np.ones(M)


       # RLS parameters — shape (Cnum, M) to support both single and multi-channel
       r1 = 10.0 * np.ones((Cnum, M))
       r4 = 10.0 * np.ones((Cnum, M))
       a = np.zeros((Cnum, M))
       b = np.zeros((Cnum, M))


       s = np.zeros((Cnum, N))


       for n in range(N):
           e = x[:, n].copy()  # shape (Cnum,)


           for k in range(M):
               # Oscillator update (kappa_k is fixed, no recalculation needed)
               tmp = kappa_k[k + 2] * (u_kp[k] + u_k[k])
               tmp2 = u_kp[k]
               u_kp[k] = tmp - u_k[k]
               u_k[k] = tmp + tmp2


               # Gain control
               denom = kappa_k[k + 2] + 1
               if denom == 0:
                   G = 1.0
               else:
                   G = 1.5 - (u_kp[k] ** 2 - (kappa_k[k + 2] - 1) / denom * u_k[k] ** 2)
               if G <= 0:
                   G = 1.0
               u_kp[k] *= G
               u_k[k] *= G


               # Phase/amplitude adaptation (simplified RLS) — vectorised over channels
               sincmp = a[:, k] * u_k[k] + b[:, k] * u_kp[k]
               e -= sincmp
               r1[:, k] = lambda_a[k] * r1[:, k] + u_k[k] ** 2
               r4[:, k] = lambda_a[k] * r4[:, k] + u_kp[k] ** 2
               a[:, k] += u_k[k] * e / r1[:, k]
               b[:, k] += u_kp[k] * e / r4[:, k]


           s[:, n] = e


       if single_channel:
           return s[0]
       return s


  
   def remove_artifact(self, x, xclean=None):


       x = np.expand_dims(x, axis=0) # shape (1, C, T)
       xclean = np.expand_dims(xclean, axis=0) if xclean is not None else None


       B, C, T = x.shape
      
       x = resample_poly(x, up=self.sampling_rate, down=512, axis=2)
       if xclean is not None:
           xclean = resample_poly(xclean, up=self.sampling_rate, down=512, axis=2)


      
       if self.apply_LPF_before_PAST:
           x_lpf = np.zeros_like(x)
           if xclean is not None:
               xclean_lpf = np.zeros_like(xclean)
           for i in range(B):
               for j in range(C):
                   x_lpf[i, j, :] = self._apply_filter(x[i, j, :], self.LPF_cutoff, self.sampling_rate, self.LPF_order)
                   if xclean is not None:
                       xclean_lpf[i, j, :] = self._apply_filter(xclean[i, j, :], self.LPF_cutoff, self.sampling_rate, self.LPF_order)
       else:
           x_lpf = x


       # print("max amplitude after LPF:", np.max(np.abs(x_lpf)))
       # print("max amplitude of clean signal after LPF:", np.max(np.abs(xclean_lpf))) if xclean is not None else None


       x_lpf_order1= self._take_derivative_along_time_3D(x_lpf, order=1)
       if xclean is not None:
           xclean_lpf_order1 = self._take_derivative_along_time_3D(xclean_lpf, order=1)
       B, C, T = x_lpf_order1.shape


       cleaned_data_order1_past = np.zeros_like(x_lpf_order1)


       if self.tracker_type == "PASTd":
           tracker = PASTd(n_channels=C, remove_k=self.remove_k, beta=self.beta_test, reorth_interval=self.reorth_interval_test)


       for i in range(B):
           mixed_sample_i = x_lpf_order1[i, :, :]
           cleaned_data_order1_past[i, :, :] = mixed_sample_i


           for t in range(T):


               x_t = mixed_sample_i[:, t]


               y_proj = tracker.update(x_t)
               cleaned_data_order1_past[i, :, t] = x_t - tracker.get_components() @ y_proj


       if self.flag_rls_after_svd:


           cleaned_data_order1_PAST_rls = np.zeros_like(cleaned_data_order1_past)


           for i in range(B):
               cleaned_data_order1_PAST_rls[i, :, :] = self._simplified_RLS_given_target_freq(cleaned_data_order1_past[i, :, :],
                                                                                               self.sampling_rate, self.rls_M, self.rls_w, self.sampling_rate)
              
           cleaned_data_order1_past = cleaned_data_order1_PAST_rls
              


       cleaned_data_order1_past = np.squeeze(cleaned_data_order1_past, axis=0)
       cleaned_data = np.cumsum(cleaned_data_order1_past, axis=1)
       cleaned_data = resample_poly(cleaned_data, up=512, down=self.sampling_rate, axis=1)

      
       if xclean is not None:
           xclean_lpf_order1 = np.squeeze(xclean_lpf_order1, axis=0)
           xclean_lpf_order1 = np.cumsum(xclean_lpf_order1, axis=-1)
           # downsample back to original sampling rate
           xclean_lpf_order1 = resample_poly(xclean_lpf_order1, up=512, down=self.sampling_rate, axis=-1)
           xclean_lpf_order1 = self._normalize_mean(xclean_lpf_order1)


       if xclean is not None:
           return cleaned_data, xclean_lpf_order1
       else:
           return cleaned_data
      

