# -*- coding: utf-8 -*-
"""
Test DEL calculation
"""
import os
cd=os.getcwd()
import numpy as np
from openfast_toolbox.tools.fatigue import equivalent_load
from matplotlib import pyplot as plt
import glob
import xarray as xr
import warnings
warnings.filterwarnings('ignore')
plt.close('all')

#%% Inputs
source=os.path.join(cd,'data/awaken/kp.turbine.z03.b0/*nc')
loads_var=['tb_bend_resultant','b1_bend_resultant']
bins_time=np.arange(np.datetime64('2025-02-26T09:00:00'),
                    np.datetime64('2025-02-26T11:30:00'),
                    np.timedelta64(600,'s'))

m={'tb_bend_resultant':3,'b1_bend_root_resultant':10}

#%% Initialization
files=np.array(sorted(glob.glob(source)))
turbine_ids=np.array([f.split('.')[-2] for f in files])

time_avg=bins_time[:-1]+(bins_time[1:]-bins_time[:-1])/2
DEL=xr.Dataset()

#%% Main
for tid in np.unique(turbine_ids):
    Data=xr.open_mfdataset(files[turbine_ids==tid])
    plt.figure(figsize=(20,10))
    ctr=1
    for v in loads_var:
        ax=plt.subplot(len(loads_var),1,ctr)
        if f'{tid}_{v}' in Data.data_vars:
            _del=[]
            for t1,t2 in zip(bins_time[:-1],bins_time[1:]):
                Data_sel=Data.where((Data.time>t1)*(Data.time<t2),drop=True)
                time=(Data_sel.time.values-Data_sel.time.values[0])/np.timedelta64(1,'s')
                
                L=Data_sel[f'{tid}_{v}'].where(Data_sel[f'qc_{tid}_{v}']==0).values
                
                _del =np.append(_del, equivalent_load(time, L, m=m[v]))
                plt.plot(Data_sel.time,L,'k')
                
            DEL[f'{tid}_{v}']=xr.DataArray(_del,coords={'time':time_avg})
            plt.grid()
            plt.plot(time_avg, DEL[f'{tid}_{v}'],'r')
        ctr+=1
            
            
            
