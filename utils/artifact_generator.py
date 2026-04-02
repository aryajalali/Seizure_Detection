import numpy as np
from scipy.signal import resample_poly
from typing import List, Tuple, Union


class IEEGArtifactGenerator:
   def __init__(
       self,
       native_fs: int = 512,
       high_fs: int = 10240,
       k1_mean: float = -0.201,
       k2_mean: float = 0.102,
   ):
       self.native_fs = native_fs
       self.high_fs = high_fs
       self.up = high_fs // native_fs
       self.dt_high = 1 / high_fs
       self.k1_mean = k1_mean
       self.k2_mean = k2_mean


   def generate_artifact_clip(
       self,
       clean_clip: np.ndarray,
       stim_channels: List[int],
       stim_rates: Union[int, List[int]] = 129,
       stim_current_low: List[float] = [73.0] * 4,
       stim_current_high: List[float] = [73.0] * 4,
       f_pulse_low: List[int] = [250] * 4,
       f_pulse_high: List[int] = [250] * 4,
       stim_start: float = 0,
       stim_end: float = 2,
       strip_distance_mean: float = 1e-1,
       normal_strip_distance_mean: float = 1e-3,
       delta_t_channels: float = 2e-4,
       return_pulse_ch: bool = False
   ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
      
      
       num_channels, native_timesteps = clean_clip.shape
       clip_duration = native_timesteps / self.native_fs # Should be 2.0
      
       # 1. Upsample clean signal
       high_res_signal = resample_poly(clean_clip, self.up, 1, axis=1)
       high_res_timesteps = high_res_signal.shape[1]
       time_vec = np.arange(0, high_res_timesteps * self.dt_high, self.dt_high)
      
       total_artifact = np.zeros((num_channels, high_res_timesteps))
       stim_pulse_ch = np.zeros(high_res_timesteps) if return_pulse_ch else None


       for i, stim_ch in enumerate(stim_channels):
           # Param mapping
           curr_low = stim_current_low[i % len(stim_current_low)]
           curr_high = stim_current_high[i % len(stim_current_high)]
           fp_low = f_pulse_low[i % len(f_pulse_low)]
           fp_high = f_pulse_high[i % len(f_pulse_high)]
           rate = stim_rates[i % len(stim_rates)] if isinstance(stim_rates, list) else stim_rates


           current = np.random.uniform(curr_low, curr_high) if curr_high > curr_low else curr_low
           f_pulse = np.random.randint(fp_low, fp_high + 1) if fp_high > fp_low else fp_low


           # Spatial Logic
           stim_strip_id = stim_ch // 8
           distances = np.zeros(num_channels)
           for ch in range(num_channels):
              
               ch_strip_id = ch // 8  # Identify strip
               if ch_strip_id == stim_strip_id:
                   distances[ch] = abs(ch - stim_ch) * normal_strip_distance_mean
               else:
                   distances[ch] = abs(ch_strip_id - stim_strip_id) * strip_distance_mean


           amplitudes = 10 ** (self.k1_mean * distances + self.k2_mean * current - 1.92)


           # Temporal Logic with safety for clip duration
           ch_start = stim_start + (i * delta_t_channels)
           ch_end = min(stim_end + (i * delta_t_channels), clip_duration)
          
           pulse_times = np.arange(ch_start, ch_end, 1 / rate)
           pulse_width = 1 / f_pulse
          
           single_ch_art = np.zeros(high_res_timesteps)


           for t_p in pulse_times:
               # Sine component
               sine_mask = (time_vec >= t_p) & (time_vec < t_p + pulse_width)
               if np.any(sine_mask):
                   single_ch_art[sine_mask] = -np.sin(2 * np.pi * f_pulse * time_vec[sine_mask])
              
               # Exponential decay (exact match to source)
               rand_delay = np.random.uniform(3/8 * pulse_width, 7/8 * pulse_width)
               decay_start = t_p + rand_delay
               exp_mask = (time_vec >= decay_start)
               if np.any(exp_mask):
                   t_exp = time_vec[exp_mask] - t_p
                   single_ch_art[exp_mask] += -np.exp(-3000 * t_exp) - np.exp(-5000 * t_exp)


               if return_pulse_ch:
                   n_m = (time_vec >= t_p) & (time_vec < t_p + pulse_width/2)
                   p_m = (time_vec >= t_p + pulse_width/2) & (time_vec < t_p + pulse_width)
                   stim_pulse_ch[n_m] = -current
                   stim_pulse_ch[p_m] = current


           total_artifact += single_ch_art * amplitudes[:, np.newaxis]


       # 3. Downsample back to Native FS
       # noisy_native = resample_poly(high_res_signal + total_artifact, 1, self.up, axis=1)
       # noisy_native = noisy_native[:, :native_timesteps]
       noisy_high = high_res_signal + total_artifact


       if return_pulse_ch:
           pulse_native = resample_poly(stim_pulse_ch, 1, self.up)
           return noisy_high.astype(np.float32), pulse_native[:native_timesteps].astype(np.float32)
      
       return noisy_high.astype(np.float32)

