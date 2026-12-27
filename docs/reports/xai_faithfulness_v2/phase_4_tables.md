# Phase 4: bảng số

Sinh bằng `python -m scripts.xai_v2.phase345_report 4`.

## Mọi điều kiện

| Bộ | Hệ | Điều kiện | AUC | Đổi AUC [KTC 95%] | FRR OP1 | Recall OP1 | FRR OP2 | Recall OP2 | Đổi quyết định OP1 (%) | Trung vị / P95 abs(Δlogit) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EpaDB | DirectMDHead | clean | 0.914 | 0.000 [0.000; 0.000] | 8.0 | 73.4 | 2.3 | 46.4 | 0.0 | 0.00 / 0.00 |
| EpaDB | DirectMDHead | pink/full/20 | 0.912 | -0.002 [-0.007; 0.004] | 9.6 | 73.9 | 2.8 | 46.9 | 4.4 | 0.56 / 2.13 |
| EpaDB | DirectMDHead | pink/full/10 | 0.905 | -0.008 [-0.019; 0.002] | 9.3 | 71.3 | 2.5 | 42.4 | 6.2 | 0.89 / 3.14 |
| EpaDB | DirectMDHead | pink/full/5 | 0.897 | -0.017 [-0.031; -0.003] | 9.3 | 69.2 | 2.3 | 36.2 | 7.6 | 1.13 / 4.01 |
| EpaDB | DirectMDHead | pink/speech_only/20 | 0.906 | -0.007 [-0.014; -0.001] | 8.5 | 68.8 | 2.3 | 42.0 | 4.2 | 0.55 / 2.32 |
| EpaDB | DirectMDHead | pink/speech_only/10 | 0.896 | -0.017 [-0.028; -0.006] | 8.9 | 66.7 | 2.2 | 37.8 | 6.6 | 0.88 / 3.35 |
| EpaDB | DirectMDHead | pink/speech_only/5 | 0.888 | -0.026 [-0.040; -0.012] | 9.9 | 66.0 | 2.4 | 35.7 | 8.2 | 1.13 / 4.14 |
| EpaDB | DirectMDHead | pink/silence_only/20 | 0.911 | -0.003 [-0.008; 0.003] | 8.3 | 70.9 | 2.4 | 45.6 | 2.9 | 0.39 / 2.03 |
| EpaDB | DirectMDHead | pink/silence_only/10 | 0.911 | -0.003 [-0.010; 0.004] | 8.4 | 71.5 | 2.5 | 45.5 | 3.6 | 0.44 / 2.38 |
| EpaDB | DirectMDHead | pink/silence_only/5 | 0.911 | -0.003 [-0.010; 0.004] | 8.5 | 71.2 | 2.4 | 44.7 | 4.0 | 0.49 / 2.57 |
| EpaDB | DirectMDHead | pink/full/10/again | 0.904 | -0.010 [-0.022; 0.003] | 9.2 | 71.1 | 2.5 | 42.0 | 5.9 | 0.87 / 3.24 |
| EpaDB | DirectMDHead | babble/full/20 | 0.909 | -0.005 [-0.011; 0.000] | 8.0 | 69.3 | 2.0 | 41.3 | 5.0 | 0.68 / 2.74 |
| EpaDB | DirectMDHead | babble/full/10 | 0.896 | -0.018 [-0.029; -0.007] | 9.6 | 67.2 | 2.0 | 37.9 | 8.2 | 1.13 / 4.37 |
| EpaDB | DirectMDHead | babble/full/5 | 0.878 | -0.036 [-0.053; -0.019] | 12.0 | 68.3 | 2.8 | 36.6 | 11.9 | 1.49 / 5.60 |
| EpaDB | DirectMDHead | babble/speech_only/20 | 0.911 | -0.003 [-0.007; 0.002] | 7.3 | 68.4 | 1.8 | 40.1 | 4.3 | 0.58 / 2.59 |
| EpaDB | DirectMDHead | babble/speech_only/10 | 0.898 | -0.016 [-0.024; -0.008] | 8.7 | 64.1 | 1.8 | 36.9 | 7.4 | 1.02 / 3.97 |
| EpaDB | DirectMDHead | babble/speech_only/5 | 0.884 | -0.030 [-0.042; -0.017] | 10.9 | 66.2 | 2.6 | 36.5 | 11.0 | 1.39 / 5.22 |
| EpaDB | DirectMDHead | babble/silence_only/20 | 0.911 | -0.003 [-0.009; 0.003] | 8.5 | 72.2 | 2.3 | 45.0 | 3.4 | 0.39 / 1.74 |
| EpaDB | DirectMDHead | babble/silence_only/10 | 0.909 | -0.005 [-0.012; 0.002] | 8.8 | 70.9 | 2.4 | 44.9 | 3.7 | 0.50 / 2.16 |
| EpaDB | DirectMDHead | babble/silence_only/5 | 0.908 | -0.006 [-0.014; 0.001] | 8.8 | 71.1 | 2.3 | 42.7 | 4.1 | 0.57 / 2.56 |
| EpaDB | DirectMDHead | babble/full/10/again | 0.897 | -0.017 [-0.027; -0.007] | 9.1 | 68.5 | 2.6 | 39.8 | 7.7 | 1.11 / 4.17 |
| EpaDB | DirectMDHead | room/full/20 | 0.908 | -0.006 [-0.010; -0.002] | 8.6 | 71.2 | 2.5 | 43.5 | 3.6 | 0.46 / 2.13 |
| EpaDB | DirectMDHead | room/full/10 | 0.902 | -0.012 [-0.017; -0.006] | 8.9 | 71.1 | 2.5 | 42.7 | 5.0 | 0.70 / 2.99 |
| EpaDB | DirectMDHead | room/full/5 | 0.897 | -0.017 [-0.024; -0.010] | 9.9 | 70.3 | 2.8 | 41.3 | 6.3 | 0.87 / 3.58 |
| EpaDB | DirectMDHead | room/speech_only/20 | 0.908 | -0.006 [-0.010; -0.003] | 8.3 | 71.2 | 2.3 | 43.8 | 3.1 | 0.37 / 1.94 |
| EpaDB | DirectMDHead | room/speech_only/10 | 0.901 | -0.013 [-0.019; -0.006] | 9.2 | 70.4 | 2.5 | 42.5 | 5.0 | 0.62 / 2.90 |
| EpaDB | DirectMDHead | room/speech_only/5 | 0.896 | -0.018 [-0.025; -0.010] | 9.9 | 69.3 | 2.7 | 41.2 | 5.8 | 0.77 / 3.42 |
| EpaDB | DirectMDHead | room/silence_only/20 | 0.913 | -0.001 [-0.005; 0.003] | 8.0 | 73.3 | 2.2 | 44.9 | 1.9 | 0.24 / 1.30 |
| EpaDB | DirectMDHead | room/silence_only/10 | 0.912 | -0.002 [-0.008; 0.003] | 8.1 | 72.0 | 2.2 | 45.3 | 2.6 | 0.34 / 1.80 |
| EpaDB | DirectMDHead | room/silence_only/5 | 0.911 | -0.003 [-0.009; 0.004] | 8.2 | 71.0 | 2.2 | 44.2 | 3.1 | 0.39 / 2.04 |
| EpaDB | DirectMDHead | room/full/10/again | 0.899 | -0.015 [-0.026; -0.004] | 9.8 | 69.7 | 2.7 | 41.4 | 5.8 | 0.74 / 3.03 |
| EpaDB | DirectMDHead | reverb/0.3 | 0.907 | -0.007 [-0.013; -0.000] | 10.6 | 75.2 | 3.3 | 46.8 | 6.7 | 0.91 / 3.21 |
| EpaDB | DirectMDHead | reverb/0.6 | 0.888 | -0.026 [-0.036; -0.017] | 13.5 | 73.1 | 3.7 | 43.9 | 10.2 | 1.35 / 4.94 |
| EpaDB | DirectMDHead | telephone | 0.908 | -0.005 [-0.009; -0.002] | 10.1 | 74.5 | 3.0 | 47.2 | 4.2 | 0.63 / 2.25 |
| EpaDB | DirectMDHead | low_pass | 0.909 | -0.005 [-0.009; -0.002] | 8.0 | 72.5 | 2.2 | 43.9 | 2.3 | 0.28 / 1.60 |
| EpaDB | DirectMDHead | clean_again | 0.914 | 0.000 [-0.000; 0.000] | 8.0 | 73.4 | 2.3 | 46.4 | 0.0 | 0.00 / 0.00 |
| EpaDB | DirectMDHead | pink/silence_only/10/frozen | 0.911 | -0.003 [-0.010; 0.003] | 8.4 | 71.1 | 2.5 | 44.7 | 3.4 | 0.43 / 2.33 |
| EpaDB | DirectMDHead | babble/silence_only/10/frozen | 0.909 | -0.005 [-0.012; 0.002] | 8.9 | 71.1 | 2.4 | 45.1 | 3.7 | 0.51 / 2.20 |
| EpaDB | DirectMDHead | room/silence_only/10/frozen | 0.912 | -0.002 [-0.007; 0.004] | 8.0 | 72.1 | 2.2 | 45.4 | 2.6 | 0.33 / 1.60 |
| EpaDB | DirectMDHead | artefact_reverb/0.3 | 0.911 | -0.003 [-0.008; 0.002] | 10.2 | 76.4 | 3.4 | 47.1 | 5.7 | 0.80 / 2.80 |
| EpaDB | DirectMDHead | artefact_reverb/0.6 | 0.896 | -0.018 [-0.030; -0.007] | 12.6 | 75.4 | 3.9 | 46.1 | 8.7 | 1.22 / 4.42 |
| EpaDB | 7c19bf8 | clean | 0.765 | 0.000 [0.000; 0.000] | 6.3 | 46.8 | 2.4 | 16.6 | 0.0 | 0.00 / 0.00 |
| EpaDB | 7c19bf8 | pink/full/20 | 0.761 | -0.004 [-0.015; 0.007] | 7.4 | 49.3 | 3.0 | 17.0 | 4.0 | 0.66 / 2.72 |
| EpaDB | 7c19bf8 | pink/full/10 | 0.739 | -0.026 [-0.046; -0.005] | 10.6 | 50.3 | 5.2 | 18.2 | 8.3 | 1.09 / 5.19 |
| EpaDB | 7c19bf8 | pink/full/5 | 0.716 | -0.049 [-0.076; -0.021] | 13.7 | 54.1 | 7.6 | 20.3 | 12.5 | 1.52 / 7.06 |
| EpaDB | 7c19bf8 | pink/speech_only/20 | 0.761 | -0.004 [-0.012; 0.005] | 7.7 | 49.2 | 3.2 | 18.3 | 4.6 | 0.67 / 3.18 |
| EpaDB | 7c19bf8 | pink/speech_only/10 | 0.736 | -0.028 [-0.043; -0.014] | 10.7 | 53.5 | 5.3 | 19.6 | 8.8 | 1.19 / 5.44 |
| EpaDB | 7c19bf8 | pink/speech_only/5 | 0.712 | -0.052 [-0.074; -0.030] | 14.4 | 56.1 | 7.6 | 19.5 | 13.3 | 1.66 / 7.41 |
| EpaDB | 7c19bf8 | pink/silence_only/20 | 0.759 | -0.006 [-0.010; -0.001] | 6.8 | 48.6 | 3.1 | 17.9 | 2.4 | 0.48 / 2.24 |
| EpaDB | 7c19bf8 | pink/silence_only/10 | 0.758 | -0.007 [-0.012; -0.002] | 6.9 | 49.5 | 3.1 | 18.1 | 3.0 | 0.56 / 2.65 |
| EpaDB | 7c19bf8 | pink/silence_only/5 | 0.757 | -0.007 [-0.013; -0.002] | 6.9 | 49.2 | 3.2 | 18.4 | 3.3 | 0.59 / 2.84 |
| EpaDB | 7c19bf8 | pink/full/10/again | 0.738 | -0.027 [-0.047; -0.007] | 10.5 | 50.5 | 5.3 | 17.7 | 8.5 | 1.08 / 5.13 |
| EpaDB | 7c19bf8 | babble/full/20 | 0.753 | -0.012 [-0.023; 0.000] | 8.1 | 49.4 | 3.6 | 17.4 | 5.7 | 0.83 / 3.76 |
| EpaDB | 7c19bf8 | babble/full/10 | 0.723 | -0.041 [-0.059; -0.023] | 13.1 | 55.4 | 7.3 | 23.6 | 12.0 | 1.51 / 7.45 |
| EpaDB | 7c19bf8 | babble/full/5 | 0.682 | -0.083 [-0.113; -0.053] | 19.6 | 60.5 | 12.7 | 25.7 | 19.5 | 2.33 / 10.58 |
| EpaDB | 7c19bf8 | babble/speech_only/20 | 0.747 | -0.017 [-0.026; -0.009] | 7.7 | 47.0 | 2.9 | 16.2 | 5.0 | 0.72 / 3.75 |
| EpaDB | 7c19bf8 | babble/speech_only/10 | 0.717 | -0.048 [-0.063; -0.032] | 12.4 | 52.8 | 6.8 | 19.7 | 11.3 | 1.41 / 6.78 |
| EpaDB | 7c19bf8 | babble/speech_only/5 | 0.680 | -0.085 [-0.114; -0.056] | 18.4 | 58.7 | 11.1 | 23.5 | 18.1 | 2.13 / 9.76 |
| EpaDB | 7c19bf8 | babble/silence_only/20 | 0.766 | 0.001 [-0.002; 0.005] | 6.9 | 50.1 | 2.8 | 17.6 | 3.0 | 0.47 / 2.12 |
| EpaDB | 7c19bf8 | babble/silence_only/10 | 0.762 | -0.003 [-0.006; 0.001] | 6.9 | 50.4 | 3.3 | 18.3 | 3.9 | 0.58 / 2.66 |
| EpaDB | 7c19bf8 | babble/silence_only/5 | 0.760 | -0.005 [-0.010; 0.000] | 6.9 | 50.2 | 3.4 | 18.5 | 4.6 | 0.65 / 3.00 |
| EpaDB | 7c19bf8 | babble/full/10/again | 0.725 | -0.039 [-0.056; -0.023] | 12.9 | 55.8 | 6.7 | 21.0 | 11.7 | 1.47 / 7.06 |
| EpaDB | 7c19bf8 | room/full/20 | 0.759 | -0.006 [-0.015; 0.003] | 7.4 | 48.4 | 3.0 | 17.0 | 3.3 | 0.52 / 2.76 |
| EpaDB | 7c19bf8 | room/full/10 | 0.744 | -0.021 [-0.035; -0.007] | 8.4 | 49.1 | 4.1 | 17.3 | 5.5 | 0.80 / 4.33 |
| EpaDB | 7c19bf8 | room/full/5 | 0.734 | -0.030 [-0.049; -0.012] | 10.1 | 50.8 | 4.9 | 18.7 | 7.8 | 1.02 / 5.40 |
| EpaDB | 7c19bf8 | room/speech_only/20 | 0.756 | -0.009 [-0.017; -0.000] | 7.1 | 46.4 | 2.9 | 15.9 | 2.9 | 0.40 / 2.71 |
| EpaDB | 7c19bf8 | room/speech_only/10 | 0.742 | -0.022 [-0.036; -0.008] | 8.0 | 48.2 | 3.6 | 17.1 | 5.0 | 0.73 / 4.37 |
| EpaDB | 7c19bf8 | room/speech_only/5 | 0.730 | -0.034 [-0.049; -0.019] | 9.6 | 49.7 | 4.5 | 17.9 | 7.3 | 0.94 / 5.53 |
| EpaDB | 7c19bf8 | room/silence_only/20 | 0.764 | -0.000 [-0.005; 0.004] | 6.6 | 49.0 | 2.7 | 17.3 | 1.4 | 0.29 / 1.57 |
| EpaDB | 7c19bf8 | room/silence_only/10 | 0.764 | -0.001 [-0.006; 0.004] | 6.7 | 49.4 | 2.7 | 17.3 | 2.1 | 0.40 / 1.99 |
| EpaDB | 7c19bf8 | room/silence_only/5 | 0.763 | -0.002 [-0.007; 0.004] | 7.0 | 49.8 | 2.8 | 17.9 | 2.6 | 0.46 / 2.30 |
| EpaDB | 7c19bf8 | room/full/10/again | 0.749 | -0.016 [-0.027; -0.004] | 8.5 | 48.6 | 3.8 | 18.6 | 5.7 | 0.84 / 4.16 |
| EpaDB | 7c19bf8 | reverb/0.3 | 0.752 | -0.013 [-0.028; 0.002] | 8.5 | 50.8 | 4.2 | 17.8 | 7.0 | 1.25 / 4.94 |
| EpaDB | 7c19bf8 | reverb/0.6 | 0.713 | -0.051 [-0.074; -0.028] | 14.0 | 57.5 | 7.6 | 21.6 | 13.2 | 1.97 / 8.26 |
| EpaDB | 7c19bf8 | telephone | 0.752 | -0.013 [-0.022; -0.003] | 6.9 | 50.0 | 2.8 | 17.3 | 4.1 | 0.72 / 2.77 |
| EpaDB | 7c19bf8 | low_pass | 0.760 | -0.004 [-0.010; 0.001] | 6.6 | 48.7 | 2.6 | 16.5 | 2.6 | 0.34 / 1.78 |
| EpaDB | 7c19bf8 | clean_again | 0.765 | 0.000 [-0.000; 0.000] | 6.3 | 46.8 | 2.4 | 16.6 | 0.0 | 0.00 / 0.00 |
| EpaDB | 7c19bf8 | pink/silence_only/10/frozen | 0.756 | -0.008 [-0.013; -0.004] | 7.0 | 49.7 | 3.0 | 18.2 | 3.0 | 0.55 / 2.63 |
| EpaDB | 7c19bf8 | babble/silence_only/10/frozen | 0.762 | -0.003 [-0.006; 0.001] | 6.9 | 50.4 | 3.3 | 18.3 | 4.0 | 0.59 / 2.68 |
| EpaDB | 7c19bf8 | room/silence_only/10/frozen | 0.762 | -0.002 [-0.006; 0.001] | 6.7 | 48.8 | 2.8 | 17.6 | 1.9 | 0.38 / 1.86 |
| EpaDB | 7c19bf8 | artefact_reverb/0.3 | 0.760 | -0.005 [-0.016; 0.007] | 7.8 | 49.8 | 3.4 | 18.0 | 6.0 | 1.05 / 4.18 |
| EpaDB | 7c19bf8 | artefact_reverb/0.6 | 0.736 | -0.029 [-0.047; -0.011] | 11.2 | 54.9 | 5.6 | 19.8 | 10.5 | 1.65 / 6.76 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | clean | 0.899 | 0.000 [0.000; 0.000] | 7.0 | 64.3 | 2.8 | 47.1 | 0.0 | 0.00 / 0.00 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | pink/full/20 | 0.897 | -0.001 [-0.003; 0.000] | 7.9 | 66.2 | 3.2 | 49.3 | 4.1 | 0.59 / 2.47 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | pink/full/10 | 0.884 | -0.015 [-0.022; -0.007] | 11.4 | 68.6 | 5.1 | 52.6 | 8.3 | 1.14 / 4.65 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | pink/full/5 | 0.865 | -0.034 [-0.055; -0.014] | 16.3 | 71.1 | 7.6 | 55.1 | 13.1 | 1.66 / 6.45 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | pink/speech_only/20 | 0.895 | -0.004 [-0.006; -0.002] | 7.8 | 64.2 | 3.1 | 46.7 | 4.4 | 0.63 / 2.60 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | pink/speech_only/10 | 0.880 | -0.019 [-0.027; -0.011] | 11.2 | 67.2 | 4.9 | 50.2 | 8.6 | 1.15 / 4.59 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | pink/speech_only/5 | 0.860 | -0.039 [-0.061; -0.017] | 15.8 | 69.3 | 6.8 | 51.3 | 13.2 | 1.67 / 6.19 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | pink/silence_only/20 | 0.899 | -0.000 [-0.003; 0.002] | 7.7 | 66.1 | 3.1 | 48.0 | 2.4 | 0.29 / 1.57 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | pink/silence_only/10 | 0.898 | -0.001 [-0.004; 0.002] | 7.9 | 66.2 | 3.2 | 48.4 | 3.0 | 0.38 / 1.94 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | pink/silence_only/5 | 0.898 | -0.001 [-0.004; 0.002] | 8.0 | 66.2 | 3.3 | 48.6 | 3.4 | 0.42 / 2.12 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | pink/full/10/again | 0.884 | -0.014 [-0.024; -0.005] | 11.4 | 68.2 | 5.2 | 52.3 | 8.4 | 1.14 / 4.64 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | babble/full/20 | 0.892 | -0.007 [-0.009; -0.004] | 8.7 | 65.1 | 3.6 | 48.0 | 5.0 | 0.67 / 2.84 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | babble/full/10 | 0.873 | -0.026 [-0.037; -0.014] | 12.5 | 67.4 | 5.5 | 49.6 | 9.8 | 1.30 / 5.16 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | babble/full/5 | 0.840 | -0.059 [-0.084; -0.034] | 19.3 | 70.0 | 8.8 | 50.8 | 16.2 | 1.98 / 7.56 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | babble/speech_only/20 | 0.891 | -0.008 [-0.012; -0.003] | 8.6 | 64.8 | 3.5 | 46.8 | 4.9 | 0.65 / 2.91 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | babble/speech_only/10 | 0.872 | -0.026 [-0.041; -0.011] | 11.9 | 66.5 | 5.2 | 48.1 | 9.7 | 1.27 / 5.07 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | babble/speech_only/5 | 0.842 | -0.057 [-0.082; -0.032] | 18.2 | 69.3 | 8.5 | 50.0 | 15.5 | 1.90 / 7.25 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | babble/silence_only/20 | 0.899 | -0.000 [-0.003; 0.003] | 7.3 | 64.6 | 2.9 | 47.2 | 1.9 | 0.24 / 1.28 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | babble/silence_only/10 | 0.897 | -0.002 [-0.005; 0.001] | 7.5 | 64.7 | 3.1 | 47.4 | 2.8 | 0.34 / 1.79 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | babble/silence_only/5 | 0.896 | -0.003 [-0.005; 0.000] | 7.7 | 64.6 | 3.1 | 47.5 | 3.2 | 0.39 / 2.06 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | babble/full/10/again | 0.877 | -0.022 [-0.030; -0.013] | 12.4 | 68.0 | 5.4 | 49.7 | 9.9 | 1.29 / 5.11 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | room/full/20 | 0.895 | -0.004 [-0.005; -0.003] | 7.9 | 65.0 | 3.2 | 47.5 | 3.2 | 0.38 / 2.00 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | room/full/10 | 0.889 | -0.010 [-0.014; -0.005] | 8.9 | 65.3 | 3.6 | 47.4 | 5.6 | 0.72 / 3.30 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | room/full/5 | 0.883 | -0.015 [-0.022; -0.009] | 9.8 | 65.2 | 4.1 | 47.4 | 7.1 | 0.95 / 4.11 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | room/speech_only/20 | 0.895 | -0.004 [-0.006; -0.002] | 7.7 | 64.1 | 3.1 | 46.4 | 2.9 | 0.33 / 1.87 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | room/speech_only/10 | 0.888 | -0.011 [-0.016; -0.005] | 8.4 | 63.0 | 3.4 | 45.6 | 5.3 | 0.69 / 3.23 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | room/speech_only/5 | 0.881 | -0.018 [-0.025; -0.010] | 9.2 | 63.0 | 3.7 | 44.7 | 7.1 | 0.92 / 4.03 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | room/silence_only/20 | 0.899 | 0.000 [-0.001; 0.001] | 7.3 | 65.8 | 2.9 | 48.1 | 1.3 | 0.16 / 0.86 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | room/silence_only/10 | 0.899 | -0.000 [-0.002; 0.001] | 7.9 | 66.8 | 3.2 | 49.5 | 2.3 | 0.28 / 1.45 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | room/silence_only/5 | 0.899 | -0.000 [-0.002; 0.002] | 8.0 | 67.0 | 3.3 | 49.6 | 2.6 | 0.33 / 1.71 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | room/full/10/again | 0.888 | -0.011 [-0.014; -0.008] | 9.0 | 64.7 | 3.8 | 46.7 | 5.8 | 0.74 / 3.34 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | reverb/0.3 | 0.881 | -0.018 [-0.025; -0.011] | 11.3 | 69.1 | 5.5 | 53.7 | 8.0 | 1.09 / 4.59 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | reverb/0.6 | 0.857 | -0.042 [-0.059; -0.024] | 16.7 | 70.6 | 8.8 | 56.9 | 13.6 | 1.66 / 6.93 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | telephone | 0.895 | -0.003 [-0.009; 0.002] | 7.7 | 64.7 | 3.4 | 49.2 | 4.9 | 0.73 / 2.80 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | low_pass | 0.897 | -0.002 [-0.005; 0.001] | 7.5 | 65.0 | 3.0 | 47.2 | 2.7 | 0.38 / 1.51 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | clean_again | 0.899 | 0.000 [-0.000; 0.000] | 7.0 | 64.3 | 2.8 | 47.1 | 0.0 | 0.00 / 0.00 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | pink/silence_only/10/frozen | 0.898 | -0.001 [-0.004; 0.002] | 7.9 | 66.2 | 3.2 | 48.6 | 3.1 | 0.38 / 1.94 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | babble/silence_only/10/frozen | 0.897 | -0.002 [-0.005; 0.001] | 7.5 | 64.7 | 3.1 | 47.4 | 2.8 | 0.34 / 1.80 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | room/silence_only/10/frozen | 0.899 | -0.000 [-0.002; 0.001] | 7.9 | 66.8 | 3.2 | 49.5 | 2.3 | 0.28 / 1.44 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | artefact_reverb/0.3 | 0.887 | -0.012 [-0.018; -0.006] | 10.8 | 68.9 | 4.9 | 52.8 | 6.9 | 0.91 / 3.93 |
| L2-ARCTIC (Vietnamese) | DirectMDHead | artefact_reverb/0.6 | 0.870 | -0.028 [-0.041; -0.015] | 13.7 | 70.1 | 7.0 | 55.2 | 10.6 | 1.37 / 5.81 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | clean | 0.888 | 0.000 [0.000; 0.000] | 6.1 | 60.3 | 6.8 | 62.0 | 0.0 | 0.00 / 0.00 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | pink/full/20 | 0.880 | -0.007 [-0.009; -0.005] | 6.5 | 59.7 | 7.1 | 61.4 | 4.5 | 0.64 / 2.72 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | pink/full/10 | 0.853 | -0.035 [-0.048; -0.021] | 9.4 | 58.5 | 10.7 | 59.4 | 9.2 | 1.21 / 5.24 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | pink/full/5 | 0.809 | -0.079 [-0.112; -0.046] | 15.5 | 57.7 | 17.4 | 59.3 | 15.9 | 1.81 / 7.89 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | pink/speech_only/20 | 0.878 | -0.010 [-0.014; -0.005] | 6.9 | 59.3 | 7.4 | 61.0 | 4.9 | 0.69 / 3.08 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | pink/speech_only/10 | 0.849 | -0.039 [-0.049; -0.029] | 10.0 | 59.1 | 11.0 | 59.9 | 9.8 | 1.29 / 5.66 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | pink/speech_only/5 | 0.808 | -0.080 [-0.104; -0.057] | 15.8 | 58.5 | 17.6 | 59.7 | 16.0 | 1.88 / 7.89 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | pink/silence_only/20 | 0.887 | -0.000 [-0.004; 0.003] | 6.3 | 61.3 | 7.0 | 62.6 | 2.3 | 0.28 / 1.57 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | pink/silence_only/10 | 0.887 | -0.001 [-0.005; 0.004] | 6.4 | 61.4 | 7.2 | 62.7 | 2.8 | 0.36 / 2.05 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | pink/silence_only/5 | 0.887 | -0.001 [-0.006; 0.004] | 6.4 | 61.7 | 7.2 | 62.5 | 2.9 | 0.39 / 2.30 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | pink/full/10/again | 0.855 | -0.033 [-0.045; -0.021] | 9.4 | 58.4 | 10.6 | 59.4 | 9.2 | 1.23 / 5.20 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | babble/full/20 | 0.882 | -0.006 [-0.008; -0.004] | 6.8 | 60.8 | 7.4 | 62.1 | 4.9 | 0.75 / 3.14 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | babble/full/10 | 0.856 | -0.031 [-0.038; -0.024] | 10.7 | 61.6 | 12.0 | 62.5 | 10.4 | 1.44 / 5.98 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | babble/full/5 | 0.798 | -0.090 [-0.123; -0.056] | 20.7 | 64.0 | 22.3 | 64.5 | 19.7 | 2.28 / 9.47 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | babble/speech_only/20 | 0.880 | -0.008 [-0.009; -0.006] | 6.7 | 60.4 | 7.3 | 61.0 | 4.8 | 0.73 / 3.27 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | babble/speech_only/10 | 0.855 | -0.033 [-0.039; -0.027] | 10.3 | 60.3 | 11.5 | 61.7 | 10.1 | 1.43 / 5.91 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | babble/speech_only/5 | 0.799 | -0.089 [-0.119; -0.060] | 19.8 | 62.6 | 21.3 | 63.9 | 18.8 | 2.26 / 9.20 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | babble/silence_only/20 | 0.888 | 0.001 [-0.002; 0.004] | 6.4 | 61.6 | 7.0 | 63.0 | 2.0 | 0.25 / 1.32 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | babble/silence_only/10 | 0.887 | -0.000 [-0.005; 0.005] | 6.4 | 61.9 | 7.1 | 62.9 | 2.7 | 0.34 / 1.91 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | babble/silence_only/5 | 0.886 | -0.001 [-0.009; 0.006] | 6.6 | 61.8 | 7.2 | 63.0 | 3.3 | 0.39 / 2.33 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | babble/full/10/again | 0.852 | -0.036 [-0.045; -0.027] | 10.9 | 60.4 | 11.9 | 61.8 | 10.5 | 1.45 / 5.98 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | room/full/20 | 0.883 | -0.004 [-0.008; -0.001] | 6.8 | 60.9 | 7.3 | 62.1 | 3.3 | 0.40 / 2.35 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | room/full/10 | 0.873 | -0.014 [-0.022; -0.006] | 7.7 | 60.7 | 8.4 | 61.9 | 6.0 | 0.78 / 3.96 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | room/full/5 | 0.865 | -0.023 [-0.031; -0.014] | 8.5 | 60.6 | 9.5 | 61.5 | 8.0 | 1.04 / 4.95 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | room/speech_only/20 | 0.882 | -0.005 [-0.010; -0.001] | 6.7 | 60.5 | 7.2 | 61.8 | 3.1 | 0.36 / 2.25 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | room/speech_only/10 | 0.873 | -0.015 [-0.024; -0.006] | 7.5 | 60.0 | 8.3 | 61.4 | 5.7 | 0.75 / 3.94 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | room/speech_only/5 | 0.864 | -0.023 [-0.034; -0.012] | 8.4 | 60.4 | 9.3 | 61.5 | 7.6 | 1.03 / 4.85 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | room/silence_only/20 | 0.888 | 0.000 [-0.001; 0.002] | 6.2 | 61.0 | 6.8 | 62.3 | 1.3 | 0.16 / 0.86 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | room/silence_only/10 | 0.888 | -0.000 [-0.004; 0.004] | 6.4 | 61.1 | 6.9 | 62.5 | 2.1 | 0.25 / 1.38 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | room/silence_only/5 | 0.887 | -0.000 [-0.005; 0.005] | 6.4 | 61.3 | 7.0 | 62.3 | 2.4 | 0.29 / 1.64 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | room/full/10/again | 0.875 | -0.013 [-0.019; -0.006] | 7.8 | 61.4 | 8.3 | 62.4 | 5.8 | 0.78 / 3.96 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | reverb/0.3 | 0.871 | -0.016 [-0.025; -0.008] | 7.4 | 60.8 | 8.3 | 62.2 | 7.3 | 1.22 / 4.40 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | reverb/0.6 | 0.844 | -0.044 [-0.059; -0.029] | 11.2 | 61.7 | 12.0 | 62.1 | 12.1 | 1.82 / 6.59 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | telephone | 0.880 | -0.007 [-0.013; -0.002] | 6.8 | 60.6 | 7.3 | 61.8 | 5.5 | 0.86 / 3.08 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | low_pass | 0.886 | -0.002 [-0.009; 0.005] | 6.8 | 61.2 | 7.4 | 62.6 | 3.2 | 0.43 / 1.90 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | clean_again | 0.888 | 0.000 [-0.000; 0.000] | 6.1 | 60.3 | 6.8 | 62.0 | 0.0 | 0.00 / 0.00 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | pink/silence_only/10/frozen | 0.887 | -0.001 [-0.005; 0.004] | 6.4 | 61.4 | 7.2 | 62.7 | 2.7 | 0.36 / 2.05 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | babble/silence_only/10/frozen | 0.887 | -0.000 [-0.005; 0.005] | 6.4 | 61.9 | 7.1 | 63.0 | 2.7 | 0.34 / 1.91 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | room/silence_only/10/frozen | 0.888 | -0.000 [-0.004; 0.004] | 6.4 | 61.1 | 6.9 | 62.4 | 2.1 | 0.25 / 1.39 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | artefact_reverb/0.3 | 0.877 | -0.011 [-0.020; -0.002] | 6.9 | 60.6 | 7.8 | 62.3 | 6.1 | 1.03 / 3.71 |
| L2-ARCTIC (Vietnamese) | 7c19bf8 | artefact_reverb/0.6 | 0.860 | -0.028 [-0.042; -0.014] | 9.0 | 61.1 | 9.8 | 62.3 | 9.6 | 1.54 / 5.45 |


## Probe nền

| Bộ | Đặc trưng | Cách chia | AUC chỉ biết âm đích | Tăng thêm [KTC 95%] | Đối chứng: trung bình | Đối chứng: lớn nhất |
| --- | --- | --- | --- | --- | --- | --- |
| EpaDB | Sound of the silence | other_speakers | 0.851 | -0.006 [-0.012; -0.001] | -0.006 | -0.002 |
| EpaDB | Sound of the silence | in_the_training_partition | 0.822 | -0.005 [-0.011; 0.002] | -0.005 | -0.001 |
| EpaDB | Sound of the silence | inside_speakers | 0.845 | -0.002 [-0.003; -0.000] | -0.001 | 0.001 |
| EpaDB | Durations of silence | other_speakers | 0.851 | -0.004 [-0.009; 0.002] | -0.003 | -0.001 |
| EpaDB | Durations of silence | in_the_training_partition | 0.822 | -0.004 [-0.010; 0.002] | -0.003 | -0.000 |
| EpaDB | Durations of silence | inside_speakers | 0.845 | 0.000 [-0.003; 0.003] | 0.000 | 0.002 |
| EpaDB | Level and spectrum of speech | other_speakers | 0.851 | -0.003 [-0.008; 0.002] | -0.009 | -0.004 |
| EpaDB | Level and spectrum of speech | in_the_training_partition | 0.822 | -0.004 [-0.011; 0.003] | -0.006 | 0.001 |
| EpaDB | Level and spectrum of speech | inside_speakers | 0.845 | -0.000 [-0.003; 0.003] | -0.001 | 0.002 |
| EpaDB | All 25 numbers | other_speakers | 0.851 | -0.012 [-0.020; -0.004] | -0.012 | -0.006 |
| EpaDB | All 25 numbers | in_the_training_partition | 0.822 | -0.010 [-0.019; -0.000] | -0.011 | -0.006 |
| EpaDB | All 25 numbers | inside_speakers | 0.845 | -0.003 [-0.006; 0.001] | -0.003 | 0.000 |
| L2-ARCTIC (Vietnamese) | Sound of the silence | other_speakers | 0.756 | -0.002 [-0.003; -0.001] | -0.002 | -0.001 |
| L2-ARCTIC (Vietnamese) | Sound of the silence | in_the_training_partition | 0.756 | -0.002 [-0.003; -0.001] | -0.002 | -0.001 |
| L2-ARCTIC (Vietnamese) | Sound of the silence | inside_speakers | 0.760 | 0.000 [-0.001; 0.001] | -0.000 | 0.001 |
| L2-ARCTIC (Vietnamese) | Durations of silence | other_speakers | 0.756 | -0.000 [-0.003; 0.003] | -0.000 | 0.000 |
| L2-ARCTIC (Vietnamese) | Durations of silence | in_the_training_partition | 0.756 | -0.000 [-0.003; 0.003] | -0.000 | 0.000 |
| L2-ARCTIC (Vietnamese) | Durations of silence | inside_speakers | 0.760 | -0.000 [-0.002; 0.001] | 0.000 | 0.001 |
| L2-ARCTIC (Vietnamese) | Level and spectrum of speech | other_speakers | 0.756 | 0.000 [-0.002; 0.002] | -0.001 | 0.000 |
| L2-ARCTIC (Vietnamese) | Level and spectrum of speech | in_the_training_partition | 0.756 | 0.000 [-0.002; 0.002] | -0.001 | 0.000 |
| L2-ARCTIC (Vietnamese) | Level and spectrum of speech | inside_speakers | 0.760 | 0.000 [-0.002; 0.003] | 0.000 | 0.002 |
| L2-ARCTIC (Vietnamese) | All 25 numbers | other_speakers | 0.756 | -0.001 [-0.005; 0.003] | -0.002 | -0.001 |
| L2-ARCTIC (Vietnamese) | All 25 numbers | in_the_training_partition | 0.756 | -0.001 [-0.005; 0.003] | -0.002 | -0.001 |
| L2-ARCTIC (Vietnamese) | All 25 numbers | inside_speakers | 0.760 | -0.000 [-0.004; 0.003] | -0.000 | 0.001 |

