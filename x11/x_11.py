import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose, STL
import numpy as np


POIDS_HENDERSON = np.array([-0.019,-0.028,0.00,0.065,0.147, 
                    0.214,0.24,0.214,0.147,0.065,                    
                    0.00,-0.028,-0.0195], dtype = float)

def M_12 (y: pd.Series) : 
    out= np.full(len(y),np.nan,dtype=float)
    for i in range(5,len(y)-6): 
        window = y.iloc[i-5 : i+7]
        out[i] = window.mean() 
    return pd.Series(out,index = y.index, name="M12")


def M_2_12(y :pd.Series) : 
    return 1/2 * (M_12(y) + M_12(y).shift(-1))

  
    
def M_3_3(y : pd.Series) : 
    #la fenetre [1,2,3,2,1]
    out= np.full(len(y),np.nan,dtype=float)
    for i in range(24,len(y)-24):
       out[i] = 1/9 * (y.iloc[i-24] + 2*y.iloc[i-12]+ 3*y.iloc[i] + 2*y.iloc[i+12] + y.iloc[i+24])
    return pd.Series(out,index = y.index, name= "M33")





def M_1_3(y : pd.Series) : 
    out= np.full(len(y),np.nan,dtype=float)
    for i in range(6,len(y)-6): 
        window = y.iloc[i-6 : i+7]
        out[i] = (np.array(window)*POIDS_HENDERSON).sum()
        
    return pd.Series(out,index = y.index, name="M13")


def M_3_5(y : pd.Series) : 
    #la fenetre [1,2,3,3,3,2,1]
    out= np.full(len(y),np.nan,dtype=float)
    for i in range(36,len(y)-36):
       out[i] = 1/15 * (y.iloc[i-36] + 2*y.iloc[i-24] + 3*y.iloc[i-12]+ 3*y.iloc[i] + 3*y.iloc[i+12] + 2*y.iloc[i+24] + y.iloc[i+36])
    return pd.Series(out,index = y.index, name= "M33")
    
    

def X_11 (y : pd.Series) : 
    trend_1 = M_2_12(y)
    seasonal_1 = y - trend_1
    M33 = M_3_3(seasonal_1)
    seasonl_2 = M33 - M_2_12(M33)
    y_1 = y - seasonl_2
    trend_2 = M_1_3(y_1)
    seasonl_3 = y - trend_2
    M35 = M_3_5(seasonl_3)
    seasonal_4 = M35 - M_2_12(M35)
    trend_3 = y - seasonal_4
    
    seasonl_estime,trend_estime = seasonal_4,trend_3

    return seasonl_estime,trend_estime


def plot_X_11(y : pd.Series) : 
    
    s,t= X_11(y)

    fig, axs = plt.subplots(2,1,figsize=(20,10),sharex=True)

    #Trend
    axs[0].plot(t, color ="tab:blue")
    axs[0].set_title("Tendance")
        
    #Seasonal
    axs[1].plot(s, color ="tab:orange")
    axs[1].set_title("Saisonnalité")
        
    plt.tight_layout()
    plt.show()
    
  
  
def plot_seasonal_decomp(y : pd.Series) : 
    
    decomp_additive = seasonal_decompose(y, model ="add",period=12)
    fig, axs = plt.subplots(3,1,figsize=(20,10),sharex=True)
    
    #Trend
    axs[0].plot(decomp_additive.trend, color ="tab:blue")
    axs[0].set_title("Tendance")
    
    #Seasonal
    axs[1].plot( decomp_additive.seasonal, color ="tab:orange")
    axs[1].set_title("Saisonnalité")
    
    #Residual
    axs[2].plot( decomp_additive.resid, color ="tab:green")
    axs[2].set_title("Résidu")
    
    plt.tight_layout()
    plt.show()