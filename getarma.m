clear;
dataname='DLB';

switch dataname
    case 'DTE' 
        load 1000data
        step=1000;
        R_data=mean(wind,2);
        cutinspeed=5;
        ratedspeed=10;
    case 'NT'
        load Nordtank_Data
        step=1800;
        R=Data(1:step,2);
        R_data=Data(1:step,1);
        cutinspeed=4.5;
        ratedspeed=18.5;
    case 'NREL'
        step=250;
        load 01062009.mat
        R_data=x2009_1_6(1:step,53);
        R=x2009_1_6(1:step,38);
        cutinspeed=5;
        ratedspeed=14;
    case 'OWEZ'
        load alldata_owez
        step=1000;
        R=R_owez(2851:2850+step);
        R_data=windspeed_adj_owez(2851:2850+step);
        cutinspeed=4;
        ratedspeed=15;
    case 'EDP' 
        load edpdata
        step=1000;
        R=power(6001:6000+step);
        R_data=mean(wind,2);
        R_data=R_data(6001:6000+step,:);
        cutinspeed=4;
        ratedspeed=13;
    case 'DLB' 
        load dlbdata
        step=650;
        R=power(1:step);
        R_data=mean(wind,2);
        R_data=R_data(1:step,:);
        cutinspeed=5;
        ratedspeed=13;
end
R=R.*(R>=1)+1*(R<1);
R=R*100/max(R);
number_train=floor(step*0.7);
nt1=floor(number_train*0.3);
nt2=floor(number_train*0.3+number_train*0.7*0.7);
energy=R;
speed=R_data;
energy_max=max(energy(1:number_train));
energy_min=min([min(energy(1:number_train)),1]);
dt=1;
t=10;
T=length(energy);
%alpha=0.73;

nR=length(R_data);
armadata50=[];armadata73=[];armadata27=[];
armadata50_multi=[];armadata73_multi=[];armadata27_multi=[];
%number_train=nR-1;
for t=number_train:(nR-1)
    display(t)
    N=250;
    datax=R_data((t-N+1):t);
    meanx=mean(datax);
    datax=datax-mean(datax);
    X=iddata(datax,[],1);
    i=1;
    para=armax(X,[1,0]);
    E=resid(para,X);
    e=E.y;
    RSS1=sum(e.*e);
    flag= true;
    m1=0;n1=1;alpha=0.05;
    while flag
        m2=2*i-1;
        n2=2*i;
        %disp([n2,m2]);
        para=armax(X,[n2,m2]);
        E=resid(para,X);
        e=E.y;
        RSS2=sum(e.*e);
        s=n2+m2-n1-m1;
        r=n2+m2;
        F=(RSS1-RSS2)/s/(RSS2/(N-r));
        %disp(finv(1-alpha,s,N-r));
        if F>=finv(1-alpha,s,N-r)
            RSS1=RSS2;
            i=i+1;
            n1=n2;
            m1=m2;
            para0=para;
            E0=E;
        else
            flag=false;
            i=i-1;
        end
    end
    n=2*i;m=n-1;
    if i<1
        n=1;m=0;
    end
    para=armax(X,[n,m]);
    yp = predict(para,X,1);
    y=yp.y(end)+meanx;
    armadata50=[armadata50;y];
    sigma=sqrt(para.NoiseVariance);
    y1=y+norminv(0.73)*sigma;
    armadata73=[armadata73;y1];
    y2=y+norminv(0.27)*sigma;
    armadata27=[armadata27;y2];
    
    %Mdl = arima(n,0,m);
    %[fit,~,~,info] = estimate(Mdl,datax);
    %[Y,YMSE,V] = forecast(fit,10,'Y0',datax);
    %armadata50_multi=[armadata50_multi,Y+meanx];
    %y1=Y+norminv(0.73)*sqrt(YMSE)+meanx;
    %armadata73_multi=[armadata73_multi,y1];
    %y2=Y+norminv(0.27)*sqrt(YMSE)+meanx;
    %armadata27_multi=[armadata27_multi,y2];
    
    [yf,x0,sysf,yf_sd]=forecast(para,X,10);
    y=yf.y+meanx;
    armadata50_multi=[armadata50_multi,y];
    y1=y+norminv(0.73)*yf_sd;
    armadata73_multi=[armadata73_multi,y1];
    y2=y+norminv(0.27)*yf_sd;
    armadata27_multi=[armadata27_multi,y2];
end
%s=strcat(dataname,'armadata');
%save(s,'armadata50','armadata73','armadata27')
armadata50_multi=armadata50_multi';
armadata73_multi=armadata73_multi';
armadata27_multi=armadata27_multi';
s=strcat(dataname,'armadata_multi');
save(s,'armadata50_multi','armadata73_multi','armadata27_multi')
