# -*- coding: utf-8 -*-
"""
Make video of PPI from NML
"""
import os
cd=os.path.dirname(__file__)
import sys
import numpy as np
import xarray as xr
from matplotlib import pyplot as plt
import matplotlib as mpl
from matplotlib import transforms
import yaml
import re
import glob
from mpl_toolkits.axes_grid1 import make_axes_locatable
import warnings
import matplotlib.image as mpimg
warnings.filterwarnings('ignore')

mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['mathtext.fontset'] = 'cm'
mpl.rcParams['font.size'] = 14
mpl.rcParams['savefig.dpi']=300

plt.close('all')

#%% Inputs
if len(sys.argv)==1:
    source_config=os.path.join(cd,'configs/config.yaml')
    sdate='2025-02-26T09:00:00'
    edate='2025-02-26T09:31:00'
else:
    source_config=sys.argv[1]
    sdate=sys.argv[2]
    edate=sys.argv[3]
    
#fixed inputs
file_duration=600#[s] scan file duration
scan_duration=30#[s] scan duration
max_time_diff=600#[s] maximum time difference lidar - scada
max_dep=3#max deprojection factor
loads_var=['active_power','reactive_power','tb_bend_foreaft','tb_bend_sideside','b1_bend_flap_root','b1_bend_edge_root','b1_pitch_angle']
rated_power=2800#[kW] rate power
H=90#[m] hub height
D=127#[m] rotor diameter

#graphic
umin=5
umax=15

#%% Functions
def dates_from_files(files):
    '''
    Extract data from data filenames
    '''
    dates=np.array([],dtype='datetime64')
    for f in files:
        match = re.search( r"\b\d{8}\.\d{6}\b", os.path.basename(f))
        datestr=match.group()
        dates=np.append(dates,np.datetime64(f'{datestr[:4]}-{datestr[4:6]}-{datestr[6:8]}T{datestr[9:11]}:{datestr[11:13]}:{datestr[13:15]}'))
    
    return dates

#%% Initialization
with open(source_config, 'r') as fid:
    config = yaml.safe_load(fid)

#file search
files={}
times={}
for s in config['source_ppi']:
    files_all=np.array(sorted(glob.glob(os.path.join(config['path_lidar'],config['source_ppi'][s]))))
    times_all=dates_from_files(files_all)
    sel=(times_all>np.datetime64(sdate))*(times_all<np.datetime64(edate)+np.timedelta64(file_duration,'s'))
    
    files[s]=files_all[sel]
    times[s]=times_all[sel]
    
#layout
Turbines=xr.open_dataset(config['source_layout'],group='turbines')
x_T={}
y_T={}
for s in config['source_ppi']:
    x_T[s]=Turbines['x_utm'][Turbines['name']==config['turbine_names'][s]].values[0]
    y_T[s]=Turbines['y_utm'][Turbines['name']==config['turbine_names'][s]].values[0]
    
#%% Main
Data_all={}
time_avg_all=np.array([],dtype='datetime64')
for s in config['source_ppi']:
    stack=[]
    for f in files[s]:
        Data=xr.open_dataset(f)
        
        time_avg=Data.time.isel(beamID=0)+(Data.time.isel(beamID=-1)-Data.time.isel(beamID=0))/2
        Data=Data.rename({'scanID':'time_avg'})
        Data=Data.assign_coords(time_avg=('time_avg', time_avg.values))

        stack=stack+[Data[['wind_speed','x','y','z']].where(Data.qc_wind_speed==0)]
    
    if len(stack)>0:
        Data_all[s]=xr.concat(stack, dim='time_avg')
        time_avg_all=np.append(time_avg_all,Data_all[s].time_avg.values)
        
time_bins=np.arange(time_avg_all.min()-np.timedelta64(scan_duration,'s')/2,time_avg_all.max()+np.timedelta64(scan_duration+1,'s')/2,np.timedelta64(scan_duration,'s'))

#load scada
yaw={}
for s in Data_all.keys():
    files=glob.glob(os.path.join(config['path_scada'],config['source_scada'][s]))
    if len(files)>0:
        Data=xr.open_mfdataset(files).rename({'WTUR.DateTime':'time'})
        
        tnum=(Data_all[s].time_avg -np.datetime64('1970-01-01T00:00:00'))/np.timedelta64(1,'s')
        tnum_scd=(Data.time -np.datetime64('1970-01-01T00:00:00'))/np.timedelta64(1,'s')
        
        time_diff=tnum_scd.interp(time=Data_all[s].time_avg,method="nearest")-tnum
        cos=np.cos(np.radians(Data['WNAC.Dir'])).interp(time=Data_all[s].time_avg)
        sin=np.sin(np.radians(Data['WNAC.Dir'])).interp(time=Data_all[s].time_avg)
        Data_all[s]['yaw']=(np.degrees(np.arctan2(sin,cos)).where(np.abs(time_diff)<max_time_diff)%360).drop_vars("time")
        
#load loads data
for s in Data_all.keys():
    files=glob.glob(os.path.join(config['path_loads'],config['source_loads'][s]))
    
    if len(files)>0:
        turbine_flag=files[0].split('.')[-2]
        loads_var_flag=[turbine_flag+'_'+v for v in loads_var]+['qc_'+turbine_flag+'_'+v for v in loads_var]
        Data=xr.open_mfdataset(files)
        
        tnum=(Data_all[s].time_avg -np.datetime64('1970-01-01T00:00:00'))/np.timedelta64(1,'s')
        tnum_lds=(Data.time -np.datetime64('1970-01-01T00:00:00'))/np.timedelta64(1,'s')
        
        Data_int=Data[loads_var_flag].interp(time=Data_all[s].time_avg)
        time_diff=tnum_lds.interp(time=Data_all[s].time_avg,method="nearest")-tnum
        for v in Data_int.data_vars:
            if 'qc' not in v:
                Data_all[s][v[3:]]=Data_int[f'{v}'].where(np.abs(time_diff)<max_time_diff)\
                                                   .where(Data_int[f'qc_{v}']==0).drop_vars("time").compute()
        
    
#make video
os.makedirs(os.path.join(cd,f'figures/ppi_video/{sdate.replace("T",".").replace("-","").replace(":","")}-{edate.replace("T",".").replace("-","").replace(":","")}'),exist_ok=True)
for t1,t2 in zip(time_bins[:-1],time_bins[1:]):
    found=0
    for s in Data_all.keys():
        sel=(Data_all[s].time_avg>t1)*(Data_all[s].time_avg<t2)
        if np.sum(sel)>0:
            sel=np.where(sel)[0][0]
            found+=1
            
            if found==1:
                fig=plt.figure(figsize=(30,20))
                
                gs = fig.add_gridspec(1, 2, width_ratios=[3,5], wspace=0.08)
                ax=fig.add_subplot(gs[0, 0])
                right = gs[0, 1].subgridspec(3, 3, hspace=0.4)
            if s=='rt1':
                ax_r1= fig.add_subplot(right[2, 0])
                ax_r2 = fig.add_subplot(right[2, 1])
                ax_r3 = fig.add_subplot(right[2, 2])
            elif s=='rt2':
                ax_r1= fig.add_subplot(right[1, 0])
                ax_r2 = fig.add_subplot(right[1, 1])
                ax_r3 = fig.add_subplot(right[1, 2])
            elif s=='rt4':
                ax_r1= fig.add_subplot(right[0, 0])
                ax_r2 = fig.add_subplot(right[0, 1])
                ax_r3 = fig.add_subplot(right[0, 2])
                
            Data_sel=Data_all[s].isel(time_avg=sel)
            x=(Data_sel.x*np.cos(np.radians(270-Data_sel.yaw))-Data_sel.y*np.sin(np.radians(270-Data_sel.yaw))).values.ravel()
            y=(Data_sel.x*np.sin(np.radians(270-Data_sel.yaw))+Data_sel.y*np.cos(np.radians(270-Data_sel.yaw))).values.ravel()
            z=Data_sel.z.values.ravel()
            dep=1/(Data_sel.x/(Data_sel.x**2+Data_sel.z**2)**0.5)
            dep=dep.where(np.abs(dep)<max_dep)
            u=(Data_sel.wind_speed*dep).values.ravel()
                
            sc1=ax.scatter(x+x_T[s]-x_T['rt1'],y+y_T[s]-y_T['rt1'],s=4,c=u,cmap='coolwarm',vmin=umin,vmax=umax)
            ax.plot(Turbines['x_utm']-x_T['rt1'],Turbines['y_utm']-y_T['rt1'],'.k',markersize=15)
            ax.arrow(x_T[s]-x_T['rt1'],y_T[s]-y_T['rt1'],np.cos(np.radians(270-Data_sel.yaw))*200,np.sin(np.radians(270-Data_sel.yaw))*200,head_width=300, head_length=100, fc='g', ec='k',width=200,alpha=0.75)
            
            ax.set_xlim([-4000,4000])
            ax.set_ylim([-4000,10000])
            
            ax.set_aspect('equal')
            ax.set_xlabel('S-N [m]')
            ax.set_ylabel('W-E [m]')
            ax.set_xticks(np.arange(-4000,4001,2000))
            ax.set_yticks(np.arange(-4000,10001,2000))
            ax.grid(True)
            
            if s!='rt3':
                img = mpimg.imread(os.path.join(cd,"figures/turbine_front.png"))  
                ax_r1.imshow(img,extent=[-2.5, 0, 0, 1], aspect='auto')
                ax_r1.bar(1,Data_sel.active_power/rated_power,color='r')
                ax_r1.bar(2,Data_sel.reactive_power/rated_power,color='g')
                ax_r1.set_xlim([-2.5,2.5])
                ax_r1.set_ylim([-0.5,1])
                ax_r1.set_xticklabels([])
                ax_r1.set_yticklabels([])
                ax_r1.set_title(config['turbine_names'][s]+': active and reactive power')
                
                height=np.float64(Data_sel.tb_bend_foreaft.attrs['description'].split('@')[1].split('m ')[0])
                Tx=Data_sel.tb_bend_foreaft/(H-height)/100
                Ty=Data_sel.tb_bend_sideside/(H-height)/100
                if np.sum(~np.isnan(Tx+Ty))>0:
                    img = mpimg.imread(os.path.join(cd,"figures/turbine_top.png"))  
                    ax_r2.imshow(img,extent=[-1,0, -2.5, 2.5], aspect='auto')
                    
                    ax_r2.arrow((Tx+0.3*np.sign(Tx)),0,-(Tx+0.3*np.sign(Tx)),0,
                                head_width=0.2, head_length=0.3, width=0.1,fc='b', ec='k', length_includes_head=True)
                    ax_r2.arrow(0,-(Ty+0.3*np.sign(Ty)),0,(Ty+0.3*np.sign(Ty)),
                                head_width=0.2, head_length=0.3, width=0.1,fc='b', ec='k', length_includes_head=True)
                    ax_r2.set_xlim([-1,4])
                    ax_r2.set_ylim([-3,3])
                    ax_r2.set_xticklabels([])
                    ax_r2.set_yticklabels([])
                    ax_r2.set_aspect('equal') 
                    ax_r2.set_title(config['turbine_names'][s]+': total thrust')
                else:
                    ax_r2.remove()
                
                My=Data_sel.b1_bend_flap_root.values/7
                Mx=Data_sel.b1_bend_edge_root.values/7
                pitch=Data_sel.b1_pitch_angle.values
                if np.sum(~np.isnan(Mx+My+pitch))>0:
                    img = mpimg.imread(os.path.join(cd,"figures/airfoil.png"))  
                    
                    ny, nx = img.shape[:2]
                    im = ax_r3.imshow(img, extent=(0, nx, 0, ny))
                    trans_data = transforms.Affine2D().rotate_deg_around(50, 150, pitch) + ax_r3.transData
                    im.set_transform(trans_data)
                    ax_r3.set_xlim(-1000, 1000)
                    ax_r3.set_ylim(-500, 1500)
                    ax_r3.set_aspect('equal')   # ✅ Keeps the original aspect ratio
                    ax_r3.arrow(50,150,-(My+150*np.sign(My))*np.sin(np.radians(pitch)),
                                (My+150*np.sign(My))*np.cos(np.radians(pitch)),
                                head_width=100, head_length=150, width=40,fc='orange', ec='k', length_includes_head=True)
                    ax_r3.arrow(50,150,-(Mx+150*np.sign(Mx))*np.cos(np.radians(pitch)),
                                -(Mx+150*np.sign(Mx))*np.sin(np.radians(pitch)),
                                head_width=100, head_length=150, width=40,fc='orange', ec='k', length_includes_head=True)

                    ax_r3.set_xticklabels([])
                    ax_r3.set_yticklabels([])
                    ax_r3.set_title(config['turbine_names'][s]+': blade-root moments')
                else:
                    ax_r3.remove()

    if found>0:
        ax.set_title(str(t1+(t2-t1)/2).replace('T',' ')[:-10])
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3%", pad=0.05)  
        plt.colorbar(sc1,cax=cax,label=r'Deprojected wind speed [m s$^{-1}$]')
        plt.subplots_adjust(top=0.95,
                        bottom=0.05,
                        left=0.05,
                        right=0.95,
                        hspace=0.1,
                        wspace=0.1)
        plt.savefig(os.path.join(cd,f'figures/ppi_video/{sdate.replace("T",".").replace("-","").replace(":","")}-{edate.replace("T",".").replace("-","").replace(":","")}',
                                 f'{str(t1)[:-10].replace("T",".").replace("-","").replace(":","")}.png'))
            
        plt.close()
        print(t1)
        
    
            