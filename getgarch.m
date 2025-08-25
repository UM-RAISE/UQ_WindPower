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

n=length(R_data);
garchdata50=[];garchdata73=[];garchdata27=[];
garchdata50_multi=[];garchdata73_multi=[];garchdata27_multi=[];
for t=number_train:(n-1)
    display(t)
    N=250;
    datax=R_data((t-N+1):t);
    bic0=1e10;
    %AR(1)-GARCH(p,g)
    for p=5:-1:1
        for q=5:-1:1
            display([p,q])
            model = arima('ARLags',1,'Variance',garch(p,q));
            try
                [fit,~,logL,info] = estimate(model,datax);
            catch
                break;
            end
            %[E0,V0,logL] = infer(fit,datax);
            %[Y,YMSE,V] = forecast(fit,1,'Y0',datax,'E0',E0,'V0',V0);
            [aic,bic] = aicbic(logL,length(info.X),length(datax));
            if bic<bic0
                bic0=bic;
                p0=p;
                q0=q;
            else
                break;
            end
        end
    end
    model = arima('ARLags',1,'Variance',garch(p0,q0));
    try
        [fit,~,~,info] = estimate(model,datax);
    catch
        garchdata50=[garchdata50;1e4];
        garchdata73=[garchdata73;1e4];
        garchdata27=[garchdata27;1e4];
        continue;
    end
    [E0,V0,logL] = infer(fit,datax);
    [Y,YMSE,V] = forecast(fit,1,'Y0',datax,'E0',E0,'V0',V0);
    garchdata50=[garchdata50;Y];
    y1=Y+norminv(0.73)*sqrt(YMSE);
    garchdata73=[garchdata73;y1];
    y2=Y+norminv(0.27)*sqrt(YMSE);
    garchdata27=[garchdata27;y2];  
    
    [Y,YMSE,V] = forecast(fit,10,'Y0',datax,'E0',E0,'V0',V0);
    garchdata50_multi=[garchdata50_multi,Y];
    y1=Y+norminv(0.73)*sqrt(YMSE);
    garchdata73_multi=[garchdata73_multi,y1];
    y2=Y+norminv(0.27)*sqrt(YMSE);
    garchdata27_multi=[garchdata27_multi,y2];
end
%s=strcat(dataname,'garchdata');
%save(s,'garchdata50','garchdata73','garchdata27')
garchdata50_multi=garchdata50_multi';
garchdata73_multi=garchdata73_multi';
garchdata27_multi=garchdata27_multi';
s=strcat(dataname,'garchdata_multi');
save(s,'garchdata50_multi','garchdata73_multi','garchdata27_multi')
