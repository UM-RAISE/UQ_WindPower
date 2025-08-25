clear;
clc;
close all;

%% Data Import & Initialization
dataname='OWEZ';

switch dataname
    case 'DTE' 
        load 1000data
        load dtearmadata
        load DTEgarchdata
        load DTErnndata
        step=1000;
        R_data=mean(wind,2);
        cutinspeed=5;
        ratedspeed=10;
        papername='WF1';
    case 'NT'
        load Nordtank_Data
        load ntarmadata
        load ntgarchdata
        %garchdata50=armadata50;
        %garchdata27=armadata27;
        %garchdata73=armadata73;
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
    case 'OWEZold'
        load alldata_owez
        load owezarmadata1
        load owezgarchdata1
        %garchdata50=armadata50;
        %garchdata27=armadata27;
        %garchdata73=armadata73;
        step=1000;
        R=R_owez(3001:3000+step);
        R_data=windspeed_adj_owez(3001:3000+step);
        cutinspeed=4;
        ratedspeed=15;
    case 'OWEZ'
        load alldata_owez
        load owezarmadata
        load owezgarchdata
        %load OWEZrnndata_mse
        load OWEZrnndata_mse
        load OWEZrnnw2p_mse.mat
        %garchdata50=armadata50;
        %garchdata27=armadata27;
        %garchdata73=armadata73;
        step=1000;
        R=R_owez(2851:2850+step);
        R_data=windspeed_adj_owez(2851:2850+step);
        cutinspeed=4;
        ratedspeed=15;
        papername='WF1';
        dt_SF=5;
        sigma1=5.4;
        sigma2=3700;
        gamma=1;
        gammafls=0.3;
        test_window=1;
        test_window_end=100;
    case 'EDP' 
        load edpdata
        load edparmadata
        load edpgarchdata
        %load EDPrnndata_mse
        load EDPrnndata_mse
        load EDPrnnw2p_mse.mat
        step=1000;
        R=power(6001:6000+step);
        R_data=mean(wind,2);
        R_data=R_data(6001:6000+step,:);
        cutinspeed=4;
        ratedspeed=10;
        papername='WF2';
        dt_SF=20;
        sigma1=4;
        sigma2=4200;
        gamma=0.3;
        gammafls=2.2;
        sigma1=6;
        sigma2=8700;
        gamma=0.4;
        gammafls=2.2;
        test_window=51;
        test_window_end=150;
    case 'DLB' 
        load dlbdata
        load dlbarmadata
        load dlbgarchdata
        load DLBrnndata_mse
        load DLBrnnw2p_mse.mat
        step=650;
        R=power(1:step);
        R_data=mean(wind,2);
        R_data=R_data(1:step,:);
        cutinspeed=5;
        ratedspeed=13;
        papername='WF3';
        dt_SF=5;
        sigma1=5.6;
        sigma2=4200;
        gamma=1.3;
        gammafls=0.1;
        test_window=1;
        test_window_end=100;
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
volatility1=mean(abs(diff(speed)));
volatility2=mean(abs(diff(speed(number_train+1:end))));
volatility5=mean(abs(diff(speed)))/mean(speed);
volatility6=mean(abs(diff(speed(number_train+1:end))))/mean(speed(number_train+1:end));
volatility9=std(speed)/mean(speed);
volatility10=std(speed(number_train+1:end))/mean(speed(number_train+1:end));

alpha=0.73;
FSpower=1;




%% parameters for Kalman
[Error_theta_diag,Error_observation]=para_kal(speed,energy,number_train,nt1,nt2,t,dt,cutinspeed,ratedspeed,50);
%Error_theta_diag=[1e-06,2.511886431509582e-06];
%Error_observation=1e-03;
%Error_theta_diag=[1e-10,1e-10];
%Error_observation=1e-10;
%% Kalman
[speed50,b50,rho50]=dykalfit(speed,nt1, t,dt,Error_theta_diag,Error_observation,50);
%[speed10,b10,rho10]=dykalfit(speed,nt1, t,dt,Error_theta_diag,Error_observation,10);
%speed=(speed50+speed10)/2;
speed=speed50(nt1+1:end);
b=b50(nt1+1:end);
rho=rho50(nt1+1:end);
number_train=number_train-nt1;
energy=energy(nt1+1:end);
T=T-nt1;
volatility3=mean(rho);
volatility4=mean(rho(number_train+1:end));
volatility7=mean(rho(1:end))/mean(speed(1:end));
volatility8=mean(rho(number_train+1:end))/mean(speed(number_train+1:end));

%% F data for training
%[ F_tr, Fs_tr, Fss_tr] = computeFsFssFt_fortrain( speed(1:number_train), energy(1:number_train) );

%figure()
%plot(speed(1:number_train),F_tr,'r.',speed(1:number_train), energy(1:number_train),'b.')

%% parameter for F 
%[sigma1, sigma2, gamma, gammafls] = par_F(speed(1:number_train), energy(1:number_train),floor(number_train*0.7));
%display([sigma1, sigma2, gamma, gammafls]);

%[F] = computeF(speed, energy, number_train, sigma1, sigma2, gamma, gammafls);
%plot(speed(number_train+1:end),F,'r.',speed(number_train+1:end),energy(number_train+1:end),'b.')
%[ F0, Fs, Fss Ft,sigma_F ] = computeFsFssFt( speed, energy, number_train,cutinspeed,ratedspeed );
%plot(speed(number_train+1:end),F,'r.',speed(number_train+1:end),F0,'k.',speed(number_train+1:end),energy(number_train+1:end),'b.')
%e1=mean((F-energy(number_train+1:end)).^2);
%e2=mean((F0-energy(number_train+1:end)).^2);
%display([e1,e2])

%sigma1=5.6;
%sigma2=4200;
%gamma=1.3;
%gammafls=0.1;

%% F_data
[ F, Fs, Fss,Fp,Fpp, Ft,sigma_F ] = computeFsFssFt( speed, energy, number_train, sigma1, sigma2, gamma, gammafls );
F=F.*(F>=energy_min)+energy_min.*(F<energy_min);
F_data=[F,Fs,Fss,Fp,Fpp,Ft];

%sigma_F=0;
%%


j=(number_train+1);
x0_sample=log(energy(j-10:j));
mu_energy_sample=(x0_sample(end)-x0_sample(1))/10;
sigma_energy_sample=std(x0_sample,0);
mu_energy_sample_bar=mu_energy_sample+sigma_energy_sample^2/2;
b_old=mu_energy_sample_bar;
rho_old=sigma_energy_sample;

e=[];data_true=energy(number_train+dt+1:end);
z=[];
A=[];B=[];
for w=1:0.1:1
    data_test_opt=[];
    mx=[];
    sx=[];
    for j=(number_train+2):(T-dt)
        F=F_data(j-number_train,1);
        Fs=F_data(j-number_train,2);
        Fss=F_data(j-number_train,3);
        Fp=F_data(j-number_train,4);
        Fpp=F_data(j-number_train,5);
        Ft=F_data(j-number_train,6);
        SF=sigma_F;
        if speed(j)>ratedspeed || speed(j)<cutinspeed
            Fs=0;Fss=0;Ft=0;SF=0;Fp=0;Fpp=0;
        end
        x0=energy(j);Fs=max([Fs,0]);
        
        %x0_sample=log(speed(j-5:j));
        %mu_energy_sample=(x0_sample(end)-x0_sample(1))/5;
        %sigma_energy_sample=std(x0_sample,0);
        %mu_energy_sample_bar=mu_energy_sample+sigma_energy_sample^2/2;
        %b(j)=mu_energy_sample_bar;
        %rho(j)=sigma_energy_sample;
        

        dt_SF1=dt_SF-1;
        if j-number_train>=dt_SF
        F0=diff(F_data(j-number_train-dt_SF1:j-number_train,1));
        P0=diff(energy(j-dt_SF1:j));
        de=P0-F0;
        ds=[];
        for i=1:dt_SF1
            %if abs(d0(i+1))>5 && X(i+2)>x1+0.5 && X(i+2)<x2-0.5 && d0(i+1)>0
            %    ds=[ds;de(i)/(abs(d0(i+1)))^(0.5)];
            %end
            ds=[ds;de(i)/(abs(F_data(j-number_train-dt_SF+i,2)))^(0.5)];
        end
        SF=std(ds);
        end
        
        
        %mu_energy=(Ft*1+b(j)*speed(j)*Fs+1/2*rho(j)^2*speed(j)^2*Fss)/x0;
        %sigma_energy=(rho(j)*speed(j)*Fs);
        %sigma_energy=sqrt(sigma_energy^2+(SF^2*abs(Fs)^(FSpower)))/x0;
        
        mu_energy=(Ft*1+b(j)*speed(j)*Fs+1/2*rho(j)^2*speed(j)^2*Fss)/x0;
        mu_energy=mu_energy+(b_old*energy(j-1)*Fp+1/2*rho_old^2*energy(j-1)^2*Fpp)/x0;
        sigma_energy=(rho(j)*speed(j)*Fs)^2+(rho_old*energy(j-1)*Fp)^2;
        sigma_energy=sqrt(sigma_energy+(SF^2*abs(Fs)^(FSpower)))/x0;
        
        b_old=mu_energy;
        rho_old=sigma_energy;
        
        mx=[mx,log(x0)+(mu_energy-sigma_energy^2/2)*dt];
        sx=[sx,sigma_energy*sqrt(dt)];
        [A1,B1]=pivalue(sx(end),[0.5,0.1]);
        A=[A,A1];
        B=[B,B1];
        para=[energy(j);mu_energy;sigma_energy;dt;w;0;0];
        %[x,fval,exitflag]=fminsearch(@(x) foption(x,para),x0);
        %if exitflag==0 || w==1
            %exitflag
            x=x0*exp((mu_energy-sigma_energy^2/2)*dt);
        %end
        %x=x0;
        if x>100
            mx(end)=log(100);
        end
        data_test_opt=[data_test_opt;x];
        mu_P=log(energy(j))+(mu_energy-0.5*sigma_energy^2)*dt;
        sigma_P=sigma_energy*sqrt(dt);
        if sigma_P>0.05
            z=[z,(log(energy(j+1))-mu_P)/sigma_P];
        end
    end

    I1=find(data_test_opt>energy_max);
    data_test_opt(I1)=data_test_opt(I1)*0+energy_max;
    I2=find(data_test_opt<energy_min);
    data_test_opt(I2)=data_test_opt(I2)*0+energy_min;
    data_true=energy(number_train+dt+2:end);
    data_test_opt1=data_test_opt;
    
    data_true=data_true(test_window:test_window_end);
    data_test_opt=data_test_opt(test_window:test_window_end);
    e=[e,[0;w;sqrt(mean((data_true-data_test_opt).^2));mean(abs(data_true-data_test_opt));...
        sqrt(sum((data_test_opt-data_true).^2.*(data_test_opt>data_true))/sum(data_test_opt>data_true))
        sqrt(sum((-data_test_opt+data_true).^2.*(data_test_opt<data_true))/sum(data_test_opt<data_true));...
        sum((data_test_opt-data_true).*(data_test_opt>data_true))/sum(data_test_opt>data_true);...
        sum((-data_test_opt+data_true).*(data_test_opt<data_true))/sum(data_test_opt<data_true);...
        sum(data_test_opt>data_true);...
        sum(data_test_opt<data_true);...
        sum(data_test_opt-data_true>1e4)/length(data_true);...
        length(I1)+length(I2)]];
end
data_test=data_test_opt;

%%
%data_true=energy(number_train+dt+2:end);
tic
[ F, Fs, Fss,Fp,Fpp, Ft,sigma_F ] = computeFsFssFt( R_data, R, nt1+number_train, sigma1, sigma2, gamma, gammafls );
F=F.*(F>=energy_min)+energy_min.*(F<energy_min);
F_data=[F,Fs,Fss,Ft];
t_value=toc
%sigma_F=0;
data_test_opt=F_data(dt+1:end-dt,1);
data_test_pers=data_test_opt;
data_test_opt=data_test_opt(test_window:test_window_end);
e=[e,[0;0;sqrt(mean((data_true-data_test_opt).^2));mean(abs(data_true-data_test_opt));...
    sqrt(sum((data_test_opt-data_true).^2.*(data_test_opt>data_true))/sum(data_test_opt>data_true))
    sqrt(sum((-data_test_opt+data_true).^2.*(data_test_opt<data_true))/sum(data_test_opt<data_true));...
    sum((data_test_opt-data_true).*(data_test_opt>data_true))/sum(data_test_opt>data_true);...
    sum((-data_test_opt+data_true).*(data_test_opt<data_true))/sum(data_test_opt<data_true);...
    sum(data_test_opt>data_true);...
    sum(data_test_opt<data_true);...
    sum(data_test_opt-data_true>1e4)/length(data_true);...
    length(I1)+length(I2)]];


data_test_opt=power_arma(R_data, R, number_train+nt1,dt,armadata50);
data_test_arma=data_test_opt;
data_test_opt=data_test_opt(test_window:test_window_end);
e=[e,[0;-1;sqrt(mean((data_true-data_test_opt).^2));mean(abs(data_true-data_test_opt));...
    sqrt(sum((data_test_opt-data_true).^2.*(data_test_opt>data_true))/sum(data_test_opt>data_true))
    sqrt(sum((-data_test_opt+data_true).^2.*(data_test_opt<data_true))/sum(data_test_opt<data_true));...
    sum((data_test_opt-data_true).*(data_test_opt>data_true))/sum(data_test_opt>data_true);...
    sum((-data_test_opt+data_true).*(data_test_opt<data_true))/sum(data_test_opt<data_true);...
    sum(data_test_opt>data_true);...
    sum(data_test_opt<data_true);...
    sum(data_test_opt-data_true>1e4)/length(data_true);...
    length(I1)+length(I2)]];

data_test_opt=power_arma(R_data, R, number_train+nt1,dt,garchdata50);
data_test_garch=data_test_opt;
data_test_opt=data_test_opt(test_window:test_window_end);
e=[e,[0;-1;sqrt(mean((data_true-data_test_opt).^2));mean(abs(data_true-data_test_opt));...
    sqrt(sum((data_test_opt-data_true).^2.*(data_test_opt>data_true))/sum(data_test_opt>data_true))
    sqrt(sum((-data_test_opt+data_true).^2.*(data_test_opt<data_true))/sum(data_test_opt<data_true));...
    sum((data_test_opt-data_true).*(data_test_opt>data_true))/sum(data_test_opt>data_true);...
    sum((-data_test_opt+data_true).*(data_test_opt<data_true))/sum(data_test_opt<data_true);...
    sum(data_test_opt>data_true);...
    sum(data_test_opt<data_true);...
    sum(data_test_opt-data_true>1e4)/length(data_true);...
    length(I1)+length(I2)]];
tic
data_test_opt=power_arma(R_data, R, number_train+nt1,dt,rnndata50_mse);
data_test_rnn=data_test_opt;
data_test_opt=data_test_opt(test_window:test_window_end);
e=[e,[0;-1;sqrt(mean((data_true-data_test_opt).^2));mean(abs(data_true-data_test_opt));...
    sqrt(sum((data_test_opt-data_true).^2.*(data_test_opt>data_true))/sum(data_test_opt>data_true))
    sqrt(sum((-data_test_opt+data_true).^2.*(data_test_opt<data_true))/sum(data_test_opt<data_true));...
    sum((data_test_opt-data_true).*(data_test_opt>data_true))/sum(data_test_opt>data_true);...
    sum((-data_test_opt+data_true).*(data_test_opt<data_true))/sum(data_test_opt<data_true);...
    sum(data_test_opt>data_true);...
    sum(data_test_opt<data_true);...
    sum(data_test_opt-data_true>1e4)/length(data_true);...
    length(I1)+length(I2)]];
t_value=t_value+toc
data_test_opt=YPred(3:end)';
data_test_rnnnp=data_test_opt;
data_test_opt=data_test_opt(test_window:test_window_end);
e=[e,[0;-1;sqrt(mean((data_true-data_test_opt).^2));mean(abs(data_true-data_test_opt));...
    sqrt(sum((data_test_opt-data_true).^2.*(data_test_opt>data_true))/sum(data_test_opt>data_true))
    sqrt(sum((-data_test_opt+data_true).^2.*(data_test_opt<data_true))/sum(data_test_opt<data_true));...
    sum((data_test_opt-data_true).*(data_test_opt>data_true))/sum(data_test_opt>data_true);...
    sum((-data_test_opt+data_true).*(data_test_opt<data_true))/sum(data_test_opt<data_true);...
    sum(data_test_opt>data_true);...
    sum(data_test_opt<data_true);...
    sum(data_test_opt-data_true>1e4)/length(data_true);...
    length(I1)+length(I2)]];





for w=1:0.1:1
    data_test_opt=[];
    mx_P=[];
    sx_P=[];
    for j=(number_train+2):(T-dt)
        
        x0=energy(j);
        x0_sample=log(energy(j-10:j));
        mu_energy_sample=(x0_sample(end)-x0_sample(1))/10;
        sigma_energy_sample=std(x0_sample,0);
        mu_energy_sample_bar=mu_energy_sample+sigma_energy_sample^2/2;
        
        mx_P=[mx_P,log(x0)+(mu_energy_sample_bar-sigma_energy_sample^2/2)*dt];
        sx_P=[sx_P,sigma_energy_sample*sqrt(dt)];
        
        %[x,fval,exitflag]=fminsearch(@(x) foption(x,para),x0);
        %if exitflag==0 || w==1
            %exitflag
            x=x0*exp((mu_energy_sample_bar-sigma_energy_sample^2/2)*dt);
        %end
        %x=x0;
        if x>100
            mx_P(end)=log(100);
        end
        data_test_opt=[data_test_opt;x];
        
    end

    I1=find(data_test_opt>energy_max);
    data_test_opt(I1)=data_test_opt(I1)*0+energy_max;
    I2=find(data_test_opt<energy_min);
    data_test_opt(I2)=data_test_opt(I2)*0+energy_min;
    data_true=energy(number_train+dt+2:end);
    data_test_opt1=data_test_opt;
    
    
    data_test_opt=data_test_opt(test_window:test_window_end);
    data_true=data_true(test_window:test_window_end);
    e=[e,[0;w;sqrt(mean((data_true-data_test_opt).^2));mean(abs(data_true-data_test_opt));...
        sqrt(sum((data_test_opt-data_true).^2.*(data_test_opt>data_true))/sum(data_test_opt>data_true))
        sqrt(sum((-data_test_opt+data_true).^2.*(data_test_opt<data_true))/sum(data_test_opt<data_true));...
        sum((data_test_opt-data_true).*(data_test_opt>data_true))/sum(data_test_opt>data_true);...
        sum((-data_test_opt+data_true).*(data_test_opt<data_true))/sum(data_test_opt<data_true);...
        sum(data_test_opt>data_true);...
        sum(data_test_opt<data_true);...
        sum(data_test_opt-data_true>1e4)/length(data_true);...
        length(I1)+length(I2)]];
end

output=[sigma1, sigma2, gamma, gammafls]
eoutput=e;





[h,p]=kstest(z,'Alpha',0.1)


%% F_data
%% F_data
[ F, Fs, Fss,Fp,Fpp, Ft,sigma_F ] = computeFsFssFt( speed, energy, number_train, sigma1, sigma2, gamma, gammafls );
F=F.*(F>=energy_min)+energy_min.*(F<energy_min);
F_data=[F,Fs,Fss,Fp,Fpp,Ft];


%% PCE
PCE=[];data_true=energy(number_train+dt+2:end);
armamean=armadata50;
armastd=(armadata73-armadata50)/norminv(0.73);
armamean=armamean(1:(step-floor(step*0.7)));
armastd=armastd(1:(step-floor(step*0.7)));
garchmean=garchdata50;
garchstd=(garchdata73-garchdata50)/norminv(0.73);
garchmean=garchmean(1:(step-floor(step*0.7)));
garchstd=garchstd(1:(step-floor(step*0.7)));
rnnmean=rnndata50_mse;
rnnstd=rnndata50_mse*0;
rnnmean=rnnmean(1:(step-floor(step*0.7)));
rnnstd=rnnstd(1:(step-floor(step*0.7)));
rnnnpdata=YPred(3:end)';

alphax=[0.05:0.05:0.95];
alphax=[alphax,0.27,0.5,0.73];
%for alpha=0.05:0.05:0.95
%alphax=[0.27,0.5,0.73]
erroralpha=[];
for i=1:22
    alpha=alphax(i);
    %w=walpha(i);
    w=alpha/(1-alpha);
    ea0=0;
    %{
    switch i
        case 1
            armadata=armadata27;
            garchdata=garchdata27;
        case 2
            armadata=armadata50;
            garchdata=garchdata50;
        case 3
            armadata=armadata73;
            garchdata=garchdata73;
    end
    %}
    data_test_opt=[];
    j=(number_train+1);
    x0_sample=log(energy(j-10:j));
    mu_energy_sample=(x0_sample(end)-x0_sample(1))/10;
    sigma_energy_sample=std(x0_sample,0);
    mu_energy_sample_bar=mu_energy_sample+sigma_energy_sample^2/2;
    b_old=mu_energy_sample_bar;
    rho_old=sigma_energy_sample;
    for j=(number_train+2):(T-dt)
        F=F_data(j-number_train,1);
        Fs=F_data(j-number_train,2);
        Fss=F_data(j-number_train,3);
        Fp=F_data(j-number_train,4);
        Fpp=F_data(j-number_train,5);
        Ft=F_data(j-number_train,6);
        SF=sigma_F;
        if speed(j)>ratedspeed || speed(j)<cutinspeed
            Fs=0;Fss=0;Ft=0;SF=0;Fp=0;Fpp=0;
        end
        x0=energy(j);Fs=max([Fs,0]);
        
        %x0_sample=log(speed(j-5:j));
        %mu_energy_sample=(x0_sample(end)-x0_sample(1))/5;
        %sigma_energy_sample=std(x0_sample,0);
        %mu_energy_sample_bar=mu_energy_sample+sigma_energy_sample^2/2;
        %b(j)=mu_energy_sample_bar;
        %rho(j)=sigma_energy_sample;
        

        dt_SF1=dt_SF-1;
        if j-number_train>=dt_SF
        F0=diff(F_data(j-number_train-dt_SF1:j-number_train,1));
        P0=diff(energy(j-dt_SF1:j));
        de=P0-F0;
        ds=[];
        for i=1:dt_SF1
            %if abs(d0(i+1))>5 && X(i+2)>x1+0.5 && X(i+2)<x2-0.5 && d0(i+1)>0
            %    ds=[ds;de(i)/(abs(d0(i+1)))^(0.5)];
            %end
            ds=[ds;de(i)/(abs(F_data(j-number_train-dt_SF+i,2)))^(0.5)];
        end
        SF=std(ds);
        end
        
        
        %mu_energy=(Ft*1+b(j)*speed(j)*Fs+1/2*rho(j)^2*speed(j)^2*Fss)/x0;
        %sigma_energy=(rho(j)*speed(j)*Fs);
        %sigma_energy=sqrt(sigma_energy^2+(SF^2*abs(Fs)^(FSpower)))/x0;
        
        mu_energy=(Ft*1+b(j)*speed(j)*Fs+1/2*rho(j)^2*speed(j)^2*Fss)/x0;
        mu_energy=mu_energy+(b_old*energy(j-1)*Fp+1/2*rho_old^2*energy(j-1)^2*Fpp)/x0;
        sigma_energy=(rho(j)*speed(j)*Fs)^2+(rho_old*energy(j-1)*Fp)^2;
        sigma_energy=sqrt(sigma_energy+(SF^2*abs(Fs)^(FSpower)))/x0;
        
        b_old=mu_energy;
        rho_old=sigma_energy;
        
        
        para=[energy(j);mu_energy;sigma_energy;dt;w;0;0];
        %[x,fval,exitflag]=fminsearch(@(x) foption(x,para),x0);
        %if exitflag==0
            %exitflag
            %x=x0*exp(mu_energy*dt);
            logmu=log(x0)+(mu_energy-sigma_energy^2/2)*dt;
            logsigma=sigma_energy*sqrt(dt);
            x=exp(logmu+logsigma*norminv(alpha));
        %end
        %if exitflag==1
            %logmu=log(x0)+(mu_energy-sigma_energy^2/2)*dt;
            %logsigma=sigma_energy*sqrt(dt);
            %xalpha=exp(logmu+logsigma*norminv(alpha));
            %if abs(xalpha-x)>ea0
                %ea0=abs(xalpha-x);
            %end
            %x=xalpha;
        %end
        %x=x0;
        data_test_opt=[data_test_opt;x];
    end
    erroralpha=[erroralpha;ea0];
    I1=find(data_test_opt>energy_max);
    data_test_opt(I1)=data_test_opt(I1)*0+energy_max;
    I2=find(data_test_opt<energy_min);
    data_test_opt(I2)=data_test_opt(I2)*0+energy_min;
    data_true=energy(number_train+dt+2:end);
    data_test_opt2=data_test_opt;
    
    data_true=data_true(test_window:test_window_end);
    data_test_opt=data_test_opt(test_window:test_window_end);
    pcerror=(data_test_opt-data_true).*(data_test_opt>data_true)*(1-alpha)+...
        (data_true-data_test_opt).*(data_test_opt<data_true)*(alpha);
    PCEw=[alpha,w,mean(pcerror)];
    PCEs=[std(pcerror)];
    if alpha==0.27
        data_test27=data_test_opt;
    end
    if alpha==0.73
        data_test73=data_test_opt;
    end
    
    data_test_opt=data_test_pers;
    data_test_opt=data_test_opt(test_window:test_window_end);
 pcerror=(data_test_opt-data_true).*(data_test_opt>data_true)*(1-alpha)+...
        (data_true-data_test_opt).*(data_test_opt<data_true)*(alpha);
PCEw=[PCEw,mean(pcerror)];   
PCEs=[PCEs,std(pcerror)];

armadata=armamean+norminv(alpha)*armastd;
data_test_opt=power_arma(R_data, R, number_train+nt1,dt,armadata);
%data_test_arma=data_test_opt;
data_test_opt=data_test_opt(test_window:test_window_end);
pcerror=(data_test_opt-data_true).*(data_test_opt>data_true)*(1-alpha)+...
        (data_true-data_test_opt).*(data_test_opt<data_true)*(alpha);
PCEw=[PCEw,mean(pcerror)];
PCEs=[PCEs,std(pcerror)];

garchdata=garchmean+norminv(alpha)*garchstd;
data_test_opt=power_arma(R_data, R, number_train+nt1,dt,garchdata);
%data_test_arma=data_test_opt;
data_test_opt=data_test_opt(test_window:test_window_end);
pcerror=(data_test_opt-data_true).*(data_test_opt>data_true)*(1-alpha)+...
        (data_true-data_test_opt).*(data_test_opt<data_true)*(alpha);
PCEw=[PCEw,mean(pcerror)];
PCEs=[PCEs,std(pcerror)];

rnndata=rnnmean+norminv(alpha)*rnnstd;
data_test_opt=power_arma(R_data, R, number_train+nt1,dt,rnndata);
%data_test_arma=data_test_opt;
data_test_opt=data_test_opt(test_window:test_window_end);
pcerror=(data_test_opt-data_true).*(data_test_opt>data_true)*(1-alpha)+...
        (data_true-data_test_opt).*(data_test_opt<data_true)*(alpha);
    
PCEw=[PCEw,mean(pcerror)];
PCEs=[PCEs,std(pcerror)];

data_test_opt=rnnnpdata;
%data_test_arma=data_test_opt;
data_test_opt=data_test_opt(test_window:test_window_end);
pcerror=(data_test_opt-data_true).*(data_test_opt>data_true)*(1-alpha)+...
        (data_true-data_test_opt).*(data_test_opt<data_true)*(alpha);
    
PCEw=[PCEw,mean(pcerror)];
PCEs=[PCEs,std(pcerror)];


data_test_opt=[];
for j=(number_train+2):(T-dt)
        
        x0=energy(j);
        x0_sample=log(energy(j-10:j));
        mu_energy_sample=(x0_sample(end)-x0_sample(1))/10;
        sigma_energy_sample=std(x0_sample,0);
        mu_energy_sample_bar=mu_energy_sample+sigma_energy_sample^2/2;
        
        %mx_P=[mx_P,log(x0)+(mu_energy_sample_bar-sigma_energy_sample^2/2)*dt];
        %sx_P=[sx_P,sigma_energy_sample*sqrt(dt)];
        
        %[x,fval,exitflag]=fminsearch(@(x) foption(x,para),x0);
        %if exitflag==0 || w==1
            %exitflag
            
            logmu=log(x0)+(mu_energy_sample_bar-sigma_energy_sample^2/2)*dt;
            logsigma=sigma_energy_sample*sqrt(dt);
            %logmu=mx_P(j-(number_train+2)+1);
            %logsigma=sx_P(j-(number_train+2)+1);
            
            
            x=exp(logmu+logsigma*norminv(alpha));
            
            %x=x0*exp(mu_energy_sample_bar*dt);
        %end
        %x=x0;
        if x>100
            mx_P(end)=log(100);
        end
        data_test_opt=[data_test_opt;x];
        
    end

    I1=find(data_test_opt>energy_max);
    data_test_opt(I1)=data_test_opt(I1)*0+energy_max;
    I2=find(data_test_opt<energy_min);
    data_test_opt(I2)=data_test_opt(I2)*0+energy_min;
    %data_true=energy(number_train+dt+2:end);
    %data_test_opt2=data_test_opt;
    data_test_opt=data_test_opt(test_window:test_window_end);
    pcerror=(data_test_opt-data_true).*(data_test_opt>data_true)*(1-alpha)+...
        (data_true-data_test_opt).*(data_test_opt<data_true)*(alpha);
PCEw=[PCEw,mean(pcerror)];
PCEs=[PCEs,std(pcerror)];
    if alpha==0.27
        data_test27_y=data_test_opt;
    end
    if alpha==0.73
        data_test73_y=data_test_opt;
    end


PCE=[PCE;[PCEw,PCEs]];
end
display(PCE(21,3:8))
ePCE=PCE(end-2:end,[1,2,3,4,5,6,7,8,9]);
eePCE=PCE(:,1:9);
PCE=PCE(1:end-3,1:9);


h1=figure();
h2=figure();
h3=figure();
h4=figure();
h5=figure();

figure(h1);
plot(speed,energy,'.')
figure(h2);
plot([nt1+1:step],R_data(nt1+1:step),[nt1+1:step],speed,'.r')

figure(h3);
%plot(floor(step*0.7)+[3:length(data_test)+2],data_test,'b',...
%    floor(step*0.7)+[3:length(data_test)+2],data_test27,'r',...
%    floor(step*0.7)+[3:length(data_test)+2],data_test73,'g',...
%    floor(step*0.7)+[3:length(data_test)+2],data_true,'k.')
plot(1:(test_window_end-test_window+1),data_test,'b',...
    1:(test_window_end-test_window+1),data_test27,'r',...
    1:(test_window_end-test_window+1),data_test73,'g',...
    1:(test_window_end-test_window+1),data_true,'k.')
xlabel('time')
ylabel('power output')
title(papername)
if strcmp(papername,'WF1')
    legend('\alpha = 50%','\alpha = 27%','\alpha = 73%','observation','Location','northwest')
else 
    legend('\alpha = 50%','\alpha = 27%','\alpha = 73%','observation','Location','northeast')
end
saveas(h3,strcat('prediction',dataname),'png')
saveas(h3,strcat('prediction',dataname),'epsc')

figure(h4);
%UL1=exp(mx+sx);
%UL3=exp(mx+3*sx);
%LL1=exp(mx-sx);
%LL3=exp(mx-3*sx);
UL1=exp(mx+B(1,:).*sx);
UL3=exp(mx+B(2,:).*sx);
LL1=exp(mx+A(1,:).*sx);
LL3=exp(mx+A(2,:).*sx);

UL1=UL1(test_window:test_window_end);
LL1=LL1(test_window:test_window_end);
UL3=UL3(test_window:test_window_end);
LL3=LL3(test_window:test_window_end);

UL1=UL1.*(UL1<=100)+100*(UL1>100);
UL3=UL3.*(UL3<=100)+100*(UL3>100);
CL=data_true';
pi1=(sum(data_true-UL1'>0)+sum(data_true-LL1'<0))/length(data_true);
pi3=(sum(data_true-UL3'>0)+sum(data_true-LL3'<0))/length(data_true);
%x=floor(step*0.7)+[3:length(data_test)+2];
x=[1:(test_window_end-test_window+1)];
x2 = [x, fliplr(x)];
inBetween = [UL3, fliplr(LL3)];
fill(x2, inBetween, 'g','facealpha',0.25);
hold on
inBetween = [UL1, fliplr(LL1)];
fill(x2, inBetween, 'r','facealpha',0.25);
hold on
%plot(floor(step*0.7)+[3:length(data_test)+2],CL,'k',...
%    floor(step*0.7)+[3:length(data_test)+2],UL1,'r',...
%    floor(step*0.7)+[3:length(data_test)+2],UL3,'g',...
%    floor(step*0.7)+[3:length(data_test)+2],LL1,'r',...
%    floor(step*0.7)+[3:length(data_test)+2],LL3,'g')
plot([1:(test_window_end-test_window+1)],CL,'k',...
    [1:(test_window_end-test_window+1)],UL1,'r',...
    [1:(test_window_end-test_window+1)],UL3,'g',...
    [1:(test_window_end-test_window+1)],LL1,'r',...
    [1:(test_window_end-test_window+1)],LL3,'g')

xlabel('time')
ylabel('power output')
title(papername)
legend('90% PI','50% PI','observation','Location','northwest')
saveas(gcf,strcat('PI',dataname),'png')
saveas(gcf,strcat('PI',dataname),'epsc')

figure(h5);
plot(PCE(:,1),PCE(:,3),'rx-',PCE(:,1),PCE(:,4),'ko-',PCE(:,1),PCE(:,5),'b*-',...
    PCE(:,1),PCE(:,6),'g+-',PCE(:,1),PCE(:,7),'cs-',PCE(:,1),PCE(:,9),'md-')
xlabel('alpha')
ylabel('PCE')
ylim([-0.1,inf])
title(papername)
legend('Proposed Approach','Persistent','ARMA','AR-GARCH','LSTM NN','End-to-End Process','Location','south')
saveas(h5,strcat('PCE_',dataname,'.png'))
saveas(gcf,strcat('PCE_',dataname),'epsc')

ee=[e(3,1),e(4,1),e(3,2),e(4,2),e(3,3),e(4,3),e(3,4),e(4,4),pi1,pi3,volatility1,volatility3,volatility5,volatility7,volatility9,volatility2,volatility4,volatility6,volatility8,volatility10];
%ePCE=PCE;
display(step)





%% reliability study

%test data

alpha=[0.05:0.05:0.95];
%alpha=[alpha,100];

p_cover_test=[];
data_PCE=[];
for i=1:length(alpha)
    p_cover_test_i=[];
    alpha_i=alpha(i);data_true=energy(number_train+dt+1:end);
e=[];
z=[];
A=[];B=[];

data_test_opt=[];
mx=[];
sx=[];
j=(number_train+1);
x0_sample=log(energy(j-10:j));
mu_energy_sample=(x0_sample(end)-x0_sample(1))/10;
sigma_energy_sample=std(x0_sample,0);
mu_energy_sample_bar=mu_energy_sample+sigma_energy_sample^2/2;
b_old=mu_energy_sample_bar;
rho_old=sigma_energy_sample;
for j=(number_train+2):(T-dt)
        F=F_data(j-number_train,1);
        Fs=F_data(j-number_train,2);
        Fss=F_data(j-number_train,3);
        Fp=F_data(j-number_train,4);
        Fpp=F_data(j-number_train,5);
        Ft=F_data(j-number_train,6);
        SF=sigma_F;
        if speed(j)>ratedspeed || speed(j)<cutinspeed
            Fs=0;Fss=0;Ft=0;SF=0;Fp=0;Fpp=0;
        end
        x0=energy(j);Fs=max([Fs,0]);
        
        %x0_sample=log(speed(j-5:j));
        %mu_energy_sample=(x0_sample(end)-x0_sample(1))/5;
        %sigma_energy_sample=std(x0_sample,0);
        %mu_energy_sample_bar=mu_energy_sample+sigma_energy_sample^2/2;
        %b(j)=mu_energy_sample_bar;
        %rho(j)=sigma_energy_sample;
        

        dt_SF1=dt_SF-1;
        if j-number_train>=dt_SF
        F0=diff(F_data(j-number_train-dt_SF1:j-number_train,1));
        P0=diff(energy(j-dt_SF1:j));
        de=P0-F0;
        ds=[];
        for i=1:dt_SF1
            %if abs(d0(i+1))>5 && X(i+2)>x1+0.5 && X(i+2)<x2-0.5 && d0(i+1)>0
            %    ds=[ds;de(i)/(abs(d0(i+1)))^(0.5)];
            %end
            ds=[ds;de(i)/(abs(F_data(j-number_train-dt_SF+i,2)))^(0.5)];
        end
        SF=std(ds);
        end
        
        
        %mu_energy=(Ft*1+b(j)*speed(j)*Fs+1/2*rho(j)^2*speed(j)^2*Fss)/x0;
        %sigma_energy=(rho(j)*speed(j)*Fs);
        %sigma_energy=sqrt(sigma_energy^2+(SF^2*abs(Fs)^(FSpower)))/x0;
        
        mu_energy=(Ft*1+b(j)*speed(j)*Fs+1/2*rho(j)^2*speed(j)^2*Fss)/x0;
        mu_energy=mu_energy+(b_old*energy(j-1)*Fp+1/2*rho_old^2*energy(j-1)^2*Fpp)/x0;
        sigma_energy=(rho(j)*speed(j)*Fs)^2+(rho_old*energy(j-1)*Fp)^2;
        sigma_energy=sqrt(sigma_energy+(SF^2*abs(Fs)^(FSpower)))/x0;
        
        b_old=mu_energy;
        rho_old=sigma_energy;
        
        mx=[mx,log(x0)+(mu_energy-sigma_energy^2/2)*dt];
        sx=[sx,sigma_energy*sqrt(dt)];
        [A1,B1]=pivalue(sx(end),[0.05,0.1]);
        A=[A,A1];
        B=[B,B1];
        para=[energy(j);mu_energy;sigma_energy;dt;w;0;0];
        %[x,fval,exitflag]=fminsearch(@(x) foption(x,para),x0);
        %if exitflag==0 || w==1
            %exitflag
            if alpha_i<100
            x=x0*exp((mu_energy-sigma_energy^2/2)*dt + norminv(alpha_i) * abs(sigma_energy) * sqrt(dt)    );
            else
            x=x0*exp((mu_energy)*dt );
            end
        %end
        %x=x0;
        if x>100
            mx(end)=log(100);
        end
        data_test_opt=[data_test_opt;x];
        mu_P=log(energy(j))+(mu_energy-0.5*sigma_energy^2)*dt;
        sigma_P=sigma_energy*sqrt(dt);
        if sigma_P>0.05
            z=[z,(log(energy(j+1))-mu_P)/sigma_P];
        end
end

I1=find(data_test_opt>energy_max);
data_test_opt(I1)=data_test_opt(I1)*0+energy_max;
I2=find(data_test_opt<energy_min);
data_test_opt(I2)=data_test_opt(I2)*0+energy_min;
data_true=energy(number_train+dt+2:end);
data_test_opt1=data_test_opt;

data_true=data_true(test_window:test_window_end);
data_test_opt=data_test_opt(test_window:test_window_end);
sx=sx(test_window:test_window_end);
e=[e,[0;w;sqrt(mean((data_true-data_test_opt).^2));mean(abs(data_true-data_test_opt));...
        sqrt(sum((data_test_opt-data_true).^2.*(data_test_opt>data_true))/sum(data_test_opt>data_true))
        sqrt(sum((-data_test_opt+data_true).^2.*(data_test_opt<data_true))/sum(data_test_opt<data_true));...
        sum((data_test_opt-data_true).*(data_test_opt>data_true))/sum(data_test_opt>data_true);...
        sum((-data_test_opt+data_true).*(data_test_opt<data_true))/sum(data_test_opt<data_true);...
        sum(data_test_opt>data_true);...
        sum(data_test_opt<data_true);...
        sum(data_test_opt-data_true>1e4)/length(data_true);...
        length(I1)+length(I2)]];
data_test=data_test_opt;

% observation
test_observation = data_true;
% prediction
test_prediction = data_test;

% observation remove 0 std
test_observation_nozero = data_true;
test_observation_nozero(sx==0)=[];
% prediction remove 0 std
test_prediction_nozero = data_test;
test_prediction_nozero(sx==0)=[];

% %cover
p_cover_test_i=[p_cover_test_i;sum(test_observation_nozero<=test_prediction_nozero) / length(test_prediction_nozero)];



data_test_opt=data_test_pers;
% prediction
data_test_opt=data_test_opt(test_window:test_window_end);
test_prediction = data_test_opt;
% %cover
p_cover_test_i=[p_cover_test_i;sum(test_observation<=test_prediction) / length(test_prediction)];

armadata=armamean+norminv(alpha_i)*armastd;
data_test_opt=power_arma(R_data, R, number_train+nt1,dt,armadata);
% prediction
data_test_opt=data_test_opt(test_window:test_window_end);
test_prediction = data_test_opt;
% %cover
p_cover_test_i=[p_cover_test_i;sum(test_observation<=test_prediction) / length(test_prediction)];


garchdata=garchmean+norminv(alpha_i)*garchstd;
data_test_opt=power_arma(R_data, R, number_train+nt1,dt,garchdata);
% prediction
data_test_opt=data_test_opt(test_window:test_window_end);
test_prediction = data_test_opt;
% %cover
p_cover_test_i=[p_cover_test_i;sum(test_observation<=test_prediction) / length(test_prediction)];

rnndata=rnnmean+norminv(alpha_i)*rnnstd;
data_test_opt=power_arma(R_data, R, number_train+nt1,dt,rnndata);
% prediction
data_test_opt=data_test_opt(test_window:test_window_end);
test_prediction = data_test_opt;
% %cover
p_cover_test_i=[p_cover_test_i;sum(test_observation<=test_prediction) / length(test_prediction)];

data_test_opt=rnnnpdata;
% prediction
data_test_opt=data_test_opt(test_window:test_window_end);
test_prediction = data_test_opt;
% %cover
p_cover_test_i=[p_cover_test_i;sum(test_observation<=test_prediction) / length(test_prediction)];


data_test_opt=[];
for j=(number_train+2):(T-dt)
        
        x0=energy(j);
        x0_sample=log(energy(j-10:j));
        mu_energy_sample=(x0_sample(end)-x0_sample(1))/10;
        sigma_energy_sample=std(x0_sample,0);
        mu_energy_sample_bar=mu_energy_sample+sigma_energy_sample^2/2;
        
        %mx_P=[mx_P,log(x0)+(mu_energy_sample_bar-sigma_energy_sample^2/2)*dt];
        %sx_P=[sx_P,sigma_energy_sample*sqrt(dt)];
        
        %[x,fval,exitflag]=fminsearch(@(x) foption(x,para),x0);
        %if exitflag==0 || w==1
            %exitflag
            
            logmu=log(x0)+(mu_energy_sample_bar-sigma_energy_sample^2/2)*dt;
            logsigma=sigma_energy_sample*sqrt(dt);
            %logmu=mx_P(j-(number_train+2)+1);
            %logsigma=sx_P(j-(number_train+2)+1);
            
            
            x=exp(logmu+logsigma*norminv(alpha_i));
            
            %x=x0*exp(mu_energy_sample_bar*dt);
        %end
        %x=x0;
        if x>100
            mx_P(end)=log(100);
        end
        data_test_opt=[data_test_opt;x];
        
    end

    I1=find(data_test_opt>energy_max);
    data_test_opt(I1)=data_test_opt(I1)*0+energy_max;
    I2=find(data_test_opt<energy_min);
    data_test_opt(I2)=data_test_opt(I2)*0+energy_min;
% prediction
data_test_opt=data_test_opt(test_window:test_window_end);
test_prediction = data_test_opt;

% %cover
p_cover_test_i=[p_cover_test_i;sum(test_observation<=test_prediction) / length(test_prediction)];


% %cover
p_cover_test=[p_cover_test,p_cover_test_i];
%plot([1:length(test_prediction)],test_prediction)
%hold on

end
figure()
plot(alpha(1:end),p_cover_test(1,1:end),'rx-',...
    ...%alpha(1:end),p_cover_test(2,1:end),'ko-',...
    alpha(1:end),p_cover_test(3,1:end),'b*-',...
    alpha(1:end),p_cover_test(4,1:end),'g+-',...
    ...%alpha(1:end),p_cover_test(5,1:end),'cs-',...
    alpha(1:end),p_cover_test(7,1:end),'md-',...
    [0,1],[0,1],'k--')
xlabel('Normal coverage')
ylabel('Emperical coverage')
legend('Proposed Approach','ARMA','AR-GRACH','End-to-End Process','Location','northwest')
%title('Reliability diagram for test data')
title(papername)
saveas(gcf,strcat('test_reliability_',dataname),'epsc')
saveas(gcf,strcat('test_reliability_',dataname),'png')

%% sharpness study
%test data

alpha=[0.05,0.95];
%alpha=[alpha,100];

PI_bound={};
data_PCE=[];
for i=1:length(alpha)
    PI_bound_i=[];
    alpha_i=alpha(i);data_true=energy(number_train+dt+1:end);
e=[];
z=[];
A=[];B=[];

data_test_opt=[];
mx=[];
sx=[];
j=(number_train+1);
x0_sample=log(energy(j-10:j));
mu_energy_sample=(x0_sample(end)-x0_sample(1))/10;
sigma_energy_sample=std(x0_sample,0);
mu_energy_sample_bar=mu_energy_sample+sigma_energy_sample^2/2;
b_old=mu_energy_sample_bar;
rho_old=sigma_energy_sample;
for j=(number_train+2):(T-dt)
        F=F_data(j-number_train,1);
        Fs=F_data(j-number_train,2);
        Fss=F_data(j-number_train,3);
        Fp=F_data(j-number_train,4);
        Fpp=F_data(j-number_train,5);
        Ft=F_data(j-number_train,6);
        SF=sigma_F;
        if speed(j)>ratedspeed || speed(j)<cutinspeed
            Fs=0;Fss=0;Ft=0;SF=0;Fp=0;Fpp=0;
        end
        x0=energy(j);Fs=max([Fs,0]);
        
        %x0_sample=log(speed(j-5:j));
        %mu_energy_sample=(x0_sample(end)-x0_sample(1))/5;
        %sigma_energy_sample=std(x0_sample,0);
        %mu_energy_sample_bar=mu_energy_sample+sigma_energy_sample^2/2;
        %b(j)=mu_energy_sample_bar;
        %rho(j)=sigma_energy_sample;
        

        dt_SF1=dt_SF-1;
        if j-number_train>=dt_SF
        F0=diff(F_data(j-number_train-dt_SF1:j-number_train,1));
        P0=diff(energy(j-dt_SF1:j));
        de=P0-F0;
        ds=[];
        for i=1:dt_SF1
            %if abs(d0(i+1))>5 && X(i+2)>x1+0.5 && X(i+2)<x2-0.5 && d0(i+1)>0
            %    ds=[ds;de(i)/(abs(d0(i+1)))^(0.5)];
            %end
            ds=[ds;de(i)/(abs(F_data(j-number_train-dt_SF+i,2)))^(0.5)];
        end
        SF=std(ds);
        end
        
        
        %mu_energy=(Ft*1+b(j)*speed(j)*Fs+1/2*rho(j)^2*speed(j)^2*Fss)/x0;
        %sigma_energy=(rho(j)*speed(j)*Fs);
        %sigma_energy=sqrt(sigma_energy^2+(SF^2*abs(Fs)^(FSpower)))/x0;
        
        mu_energy=(Ft*1+b(j)*speed(j)*Fs+1/2*rho(j)^2*speed(j)^2*Fss)/x0;
        mu_energy=mu_energy+(b_old*energy(j-1)*Fp+1/2*rho_old^2*energy(j-1)^2*Fpp)/x0;
        sigma_energy=(rho(j)*speed(j)*Fs)^2+(rho_old*energy(j-1)*Fp)^2;
        sigma_energy=sqrt(sigma_energy+(SF^2*abs(Fs)^(FSpower)))/x0;
        
        b_old=mu_energy;
        rho_old=sigma_energy;
        
        mx=[mx,log(x0)+(mu_energy-sigma_energy^2/2)*dt];
        sx=[sx,sigma_energy*sqrt(dt)];
        [A1,B1]=pivalue(sx(end),[0.05,0.1]);
        A=[A,A1];
        B=[B,B1];
        para=[energy(j);mu_energy;sigma_energy;dt;w;0;0];
        %[x,fval,exitflag]=fminsearch(@(x) foption(x,para),x0);
        %if exitflag==0 || w==1
            %exitflag
            if alpha_i<100
            x=x0*exp((mu_energy-sigma_energy^2/2)*dt + norminv(alpha_i) * abs(sigma_energy) * sqrt(dt)    );
            else
            x=x0*exp((mu_energy)*dt );
            end
        %end
        %x=x0;
        if x>100
            mx(end)=log(100);
        end
        data_test_opt=[data_test_opt;x];
        mu_P=log(energy(j))+(mu_energy-0.5*sigma_energy^2)*dt;
        sigma_P=sigma_energy*sqrt(dt);
        if sigma_P>0.05
            z=[z,(log(energy(j+1))-mu_P)/sigma_P];
        end
end

I1=find(data_test_opt>energy_max);
data_test_opt(I1)=data_test_opt(I1)*0+energy_max;
I2=find(data_test_opt<energy_min);
data_test_opt(I2)=data_test_opt(I2)*0+energy_min;
data_true=energy(number_train+dt+2:end);
data_test_opt1=data_test_opt;

data_true=data_true(test_window:test_window_end);
data_test_opt=data_test_opt(test_window:test_window_end);
    
e=[e,[0;w;sqrt(mean((data_true-data_test_opt).^2));mean(abs(data_true-data_test_opt));...
        sqrt(sum((data_test_opt-data_true).^2.*(data_test_opt>data_true))/sum(data_test_opt>data_true))
        sqrt(sum((-data_test_opt+data_true).^2.*(data_test_opt<data_true))/sum(data_test_opt<data_true));...
        sum((data_test_opt-data_true).*(data_test_opt>data_true))/sum(data_test_opt>data_true);...
        sum((-data_test_opt+data_true).*(data_test_opt<data_true))/sum(data_test_opt<data_true);...
        sum(data_test_opt>data_true);...
        sum(data_test_opt<data_true);...
        sum(data_test_opt-data_true>1e4)/length(data_true);...
        length(I1)+length(I2)]];
data_test=data_test_opt;
PI_bound_i=[PI_bound_i,data_test_opt];



data_test_opt=data_test_pers;
data_test_opt=data_test_opt(test_window:test_window_end);
PI_bound_i=[PI_bound_i,data_test_opt];

armadata=armamean+norminv(alpha_i)*armastd;
data_test_opt=power_arma(R_data, R, number_train+nt1,dt,armadata);
data_test_opt=data_test_opt(test_window:test_window_end);
PI_bound_i=[PI_bound_i,data_test_opt];


garchdata=garchmean+norminv(alpha_i)*garchstd;
data_test_opt=power_arma(R_data, R, number_train+nt1,dt,garchdata);
data_test_opt=data_test_opt(test_window:test_window_end);
PI_bound_i=[PI_bound_i,data_test_opt];

rnndata=rnnmean+norminv(alpha_i)*rnnstd;
data_test_opt=power_arma(R_data, R, number_train+nt1,dt,rnndata);
data_test_opt=data_test_opt(test_window:test_window_end);
PI_bound_i=[PI_bound_i,data_test_opt];

data_test_opt=rnnnpdata;
data_test_opt=data_test_opt(test_window:test_window_end);
PI_bound_i=[PI_bound_i,data_test_opt];


data_test_opt=[];
for j=(number_train+2):(T-dt)
        
        x0=energy(j);
        x0_sample=log(energy(j-10:j));
        mu_energy_sample=(x0_sample(end)-x0_sample(1))/10;
        sigma_energy_sample=std(x0_sample,0);
        mu_energy_sample_bar=mu_energy_sample+sigma_energy_sample^2/2;
        
        %mx_P=[mx_P,log(x0)+(mu_energy_sample_bar-sigma_energy_sample^2/2)*dt];
        %sx_P=[sx_P,sigma_energy_sample*sqrt(dt)];
        
        %[x,fval,exitflag]=fminsearch(@(x) foption(x,para),x0);
        %if exitflag==0 || w==1
            %exitflag
            
            logmu=log(x0)+(mu_energy_sample_bar-sigma_energy_sample^2/2)*dt;
            logsigma=sigma_energy_sample*sqrt(dt);
            %logmu=mx_P(j-(number_train+2)+1);
            %logsigma=sx_P(j-(number_train+2)+1);
            
            
            x=exp(logmu+logsigma*norminv(alpha_i));
            
            %x=x0*exp(mu_energy_sample_bar*dt);
        %end
        %x=x0;
        if x>100
            mx_P(end)=log(100);
        end
        data_test_opt=[data_test_opt;x];
        
    end

    I1=find(data_test_opt>energy_max);
    data_test_opt(I1)=data_test_opt(I1)*0+energy_max;
    I2=find(data_test_opt<energy_min);
    data_test_opt(I2)=data_test_opt(I2)*0+energy_min;
    
    data_test_opt=data_test_opt(test_window:test_window_end);
PI_bound_i=[PI_bound_i,data_test_opt];


% %cover
PI_bound{end+1}=PI_bound_i;
%plot([1:length(test_prediction)],test_prediction)
%hold on

end

sharpness=PI_bound{2}-PI_bound{1};

figure()
boxplot(sharpness(:,[1,3,4,7]),'Labels',{'Proposed Approach','ARMA','AR-GRACH','End-to-End Process'})
ylabel('Sharpness for 90% PI')
set(gca,'FontSize',10,'XTickLabelRotation',0)
%title('sharpness')
title(papername)
saveas(gcf,strcat('sharpness_',dataname),'epsc')
saveas(gcf,strcat('sharpness_',dataname),'png')


%% Winkler Score

alpha=[0.05,0.95];
%alpha=[alpha,100];

PCE_point={};
%data_PCE=[];
for i=1:length(alpha)
    PCE_point_i=[];
    alpha_i=alpha(i);data_true=energy(number_train+dt+1:end);
e=[];
z=[];
A=[];B=[];

data_test_opt=[];
mx=[];
sx=[];
j=(number_train+1);
x0_sample=log(energy(j-10:j));
mu_energy_sample=(x0_sample(end)-x0_sample(1))/10;
sigma_energy_sample=std(x0_sample,0);
mu_energy_sample_bar=mu_energy_sample+sigma_energy_sample^2/2;
b_old=mu_energy_sample_bar;
rho_old=sigma_energy_sample;
for j=(number_train+2):(T-dt)
        F=F_data(j-number_train,1);
        Fs=F_data(j-number_train,2);
        Fss=F_data(j-number_train,3);
        Fp=F_data(j-number_train,4);
        Fpp=F_data(j-number_train,5);
        Ft=F_data(j-number_train,6);
        SF=sigma_F;
        if speed(j)>ratedspeed || speed(j)<cutinspeed
            Fs=0;Fss=0;Ft=0;SF=0;Fp=0;Fpp=0;
        end
        x0=energy(j);Fs=max([Fs,0]);
        
        %x0_sample=log(speed(j-5:j));
        %mu_energy_sample=(x0_sample(end)-x0_sample(1))/5;
        %sigma_energy_sample=std(x0_sample,0);
        %mu_energy_sample_bar=mu_energy_sample+sigma_energy_sample^2/2;
        %b(j)=mu_energy_sample_bar;
        %rho(j)=sigma_energy_sample;
        

        dt_SF1=dt_SF-1;
        if j-number_train>=dt_SF
        F0=diff(F_data(j-number_train-dt_SF1:j-number_train,1));
        P0=diff(energy(j-dt_SF1:j));
        de=P0-F0;
        ds=[];
        for i=1:dt_SF1
            %if abs(d0(i+1))>5 && X(i+2)>x1+0.5 && X(i+2)<x2-0.5 && d0(i+1)>0
            %    ds=[ds;de(i)/(abs(d0(i+1)))^(0.5)];
            %end
            ds=[ds;de(i)/(abs(F_data(j-number_train-dt_SF+i,2)))^(0.5)];
        end
        SF=std(ds);
        end
        
        
        %mu_energy=(Ft*1+b(j)*speed(j)*Fs+1/2*rho(j)^2*speed(j)^2*Fss)/x0;
        %sigma_energy=(rho(j)*speed(j)*Fs);
        %sigma_energy=sqrt(sigma_energy^2+(SF^2*abs(Fs)^(FSpower)))/x0;
        
        mu_energy=(Ft*1+b(j)*speed(j)*Fs+1/2*rho(j)^2*speed(j)^2*Fss)/x0;
        mu_energy=mu_energy+(b_old*energy(j-1)*Fp+1/2*rho_old^2*energy(j-1)^2*Fpp)/x0;
        sigma_energy=(rho(j)*speed(j)*Fs)^2+(rho_old*energy(j-1)*Fp)^2;
        sigma_energy=sqrt(sigma_energy+(SF^2*abs(Fs)^(FSpower)))/x0;
        
        b_old=mu_energy;
        rho_old=sigma_energy;
        
        mx=[mx,log(x0)+(mu_energy-sigma_energy^2/2)*dt];
        sx=[sx,sigma_energy*sqrt(dt)];
        [A1,B1]=pivalue(sx(end),[0.05,0.1]);
        A=[A,A1];
        B=[B,B1];
        para=[energy(j);mu_energy;sigma_energy;dt;w;0;0];
        %[x,fval,exitflag]=fminsearch(@(x) foption(x,para),x0);
        %if exitflag==0 || w==1
            %exitflag
            if alpha_i<100
            x=x0*exp((mu_energy-sigma_energy^2/2)*dt + norminv(alpha_i) * abs(sigma_energy) * sqrt(dt)    );
            else
            x=x0*exp((mu_energy)*dt );
            end
        %end
        %x=x0;
        if x>100
            mx(end)=log(100);
        end
        data_test_opt=[data_test_opt;x];
        mu_P=log(energy(j))+(mu_energy-0.5*sigma_energy^2)*dt;
        sigma_P=sigma_energy*sqrt(dt);
        if sigma_P>0.05
            z=[z,(log(energy(j+1))-mu_P)/sigma_P];
        end
end

I1=find(data_test_opt>energy_max);
data_test_opt(I1)=data_test_opt(I1)*0+energy_max;
I2=find(data_test_opt<energy_min);
data_test_opt(I2)=data_test_opt(I2)*0+energy_min;
data_true=energy(number_train+dt+2:end);
data_test_opt1=data_test_opt;

data_true=data_true(test_window:test_window_end);
data_test_opt=data_test_opt(test_window:test_window_end);
    
e=[e,[0;w;sqrt(mean((data_true-data_test_opt).^2));mean(abs(data_true-data_test_opt));...
        sqrt(sum((data_test_opt-data_true).^2.*(data_test_opt>data_true))/sum(data_test_opt>data_true))
        sqrt(sum((-data_test_opt+data_true).^2.*(data_test_opt<data_true))/sum(data_test_opt<data_true));...
        sum((data_test_opt-data_true).*(data_test_opt>data_true))/sum(data_test_opt>data_true);...
        sum((-data_test_opt+data_true).*(data_test_opt<data_true))/sum(data_test_opt<data_true);...
        sum(data_test_opt>data_true);...
        sum(data_test_opt<data_true);...
        sum(data_test_opt-data_true>1e4)/length(data_true);...
        length(I1)+length(I2)]];
data_test=data_test_opt;
pcerror=(data_test_opt-data_true).*(data_test_opt>data_true)*(1-alpha_i)+...
        (data_true-data_test_opt).*(data_test_opt<data_true)*(alpha_i);
PCE_point_i=[PCE_point_i,pcerror];



data_test_opt=data_test_pers;
data_test_opt=data_test_opt(test_window:test_window_end);
pcerror=(data_test_opt-data_true).*(data_test_opt>data_true)*(1-alpha_i)+...
        (data_true-data_test_opt).*(data_test_opt<data_true)*(alpha_i);
PCE_point_i=[PCE_point_i,pcerror];

armadata=armamean+norminv(alpha_i)*armastd;
data_test_opt=power_arma(R_data, R, number_train+nt1,dt,armadata);
data_test_opt=data_test_opt(test_window:test_window_end);
pcerror=(data_test_opt-data_true).*(data_test_opt>data_true)*(1-alpha_i)+...
        (data_true-data_test_opt).*(data_test_opt<data_true)*(alpha_i);
PCE_point_i=[PCE_point_i,pcerror];


garchdata=garchmean+norminv(alpha_i)*garchstd;
data_test_opt=power_arma(R_data, R, number_train+nt1,dt,garchdata);
data_test_opt=data_test_opt(test_window:test_window_end);
pcerror=(data_test_opt-data_true).*(data_test_opt>data_true)*(1-alpha_i)+...
        (data_true-data_test_opt).*(data_test_opt<data_true)*(alpha_i);
PCE_point_i=[PCE_point_i,pcerror];

rnndata=rnnmean+norminv(alpha_i)*rnnstd;
data_test_opt=power_arma(R_data, R, number_train+nt1,dt,rnndata);
data_test_opt=data_test_opt(test_window:test_window_end);
pcerror=(data_test_opt-data_true).*(data_test_opt>data_true)*(1-alpha_i)+...
        (data_true-data_test_opt).*(data_test_opt<data_true)*(alpha_i);
PCE_point_i=[PCE_point_i,pcerror];

data_test_opt=rnnnpdata;
data_test_opt=data_test_opt(test_window:test_window_end);
pcerror=(data_test_opt-data_true).*(data_test_opt>data_true)*(1-alpha_i)+...
        (data_true-data_test_opt).*(data_test_opt<data_true)*(alpha_i);
PCE_point_i=[PCE_point_i,pcerror];


data_test_opt=[];
for j=(number_train+2):(T-dt)
        
        x0=energy(j);
        x0_sample=log(energy(j-10:j));
        mu_energy_sample=(x0_sample(end)-x0_sample(1))/10;
        sigma_energy_sample=std(x0_sample,0);
        mu_energy_sample_bar=mu_energy_sample+sigma_energy_sample^2/2;
        
        %mx_P=[mx_P,log(x0)+(mu_energy_sample_bar-sigma_energy_sample^2/2)*dt];
        %sx_P=[sx_P,sigma_energy_sample*sqrt(dt)];
        
        %[x,fval,exitflag]=fminsearch(@(x) foption(x,para),x0);
        %if exitflag==0 || w==1
            %exitflag
            
            logmu=log(x0)+(mu_energy_sample_bar-sigma_energy_sample^2/2)*dt;
            logsigma=sigma_energy_sample*sqrt(dt);
            %logmu=mx_P(j-(number_train+2)+1);
            %logsigma=sx_P(j-(number_train+2)+1);
            
            
            x=exp(logmu+logsigma*norminv(alpha_i));
            
            %x=x0*exp(mu_energy_sample_bar*dt);
        %end
        %x=x0;
        if x>100
            mx_P(end)=log(100);
        end
        data_test_opt=[data_test_opt;x];
        
    end

    I1=find(data_test_opt>energy_max);
    data_test_opt(I1)=data_test_opt(I1)*0+energy_max;
    I2=find(data_test_opt<energy_min);
    data_test_opt(I2)=data_test_opt(I2)*0+energy_min;
    
    data_test_opt=data_test_opt(test_window:test_window_end);
pcerror=(data_test_opt-data_true).*(data_test_opt>data_true)*(1-alpha_i)+...
        (data_true-data_test_opt).*(data_test_opt<data_true)*(alpha_i);
PCE_point_i=[PCE_point_i,pcerror];


% %cover
PCE_point{end+1}=PCE_point_i;
%plot([1:length(test_prediction)],test_prediction)
%hold on

end

winkler_score=2*(PCE_point{2}+PCE_point{1})/0.1;

figure()
boxplot(winkler_score(:,[1,3,4,7]),'Labels',{'Proposed Approach','ARMA','AR-GRACH','End-to-End Process'})
ylabel('Winkler Score for 90% PI')
set(gca,'FontSize',10,'XTickLabelRotation',0)
%title('sharpness')
title(papername)
saveas(gcf,strcat('winkler_',dataname),'epsc')
saveas(gcf,strcat('winkler_',dataname),'png')


%{
%% CRPS
%test data

alpha=[0.5];
%alpha=[alpha,100];

CRPS=[];
data_PCE=[];
for i=1:length(alpha)
    
    alpha_i=alpha(i);data_true=energy(number_train+dt+1:end);
e=[];
z=[];
A=[];B=[];

data_test_opt=[];
mx=[];
sx=[];
CRPS_i=[];
for j=(number_train+2):(T-dt)
    
        F=F_data(j-number_train,1);
        Fs=F_data(j-number_train,2);
        Fss=F_data(j-number_train,3);
        Ft=F_data(j-number_train,4);
        SF=sigma_F;
        if speed(j)>ratedspeed || speed(j)<cutinspeed
            Fs=0;Fss=0;Ft=0;SF=0;
        end
        x0=energy(j);Fs=max([Fs,0]);
        

        dt_SF1=dt_SF-1;
        if j-number_train>=dt_SF
        F0=diff(F_data(j-number_train-dt_SF1:j-number_train,1));
        P0=diff(energy(j-dt_SF1:j));
        de=P0-F0;
        ds=[];
        for i=1:dt_SF1
            %if abs(d0(i+1))>5 && X(i+2)>x1+0.5 && X(i+2)<x2-0.5 && d0(i+1)>0
            %    ds=[ds;de(i)/(abs(d0(i+1)))^(0.5)];
            %end
            ds=[ds;de(i)/(abs(F_data(j-number_train-dt_SF+i,2)))^(0.5)];
        end
        SF=std(ds);
        end
        
        mu_energy=(Ft*1+b(j)*speed(j)*Fs+1/2*rho(j)^2*speed(j)^2*Fss)/x0;
        sigma_energy=(rho(j)*speed(j)*Fs);
        sigma_energy=sqrt(sigma_energy^2+(SF^2*abs(Fs)^(FSpower)))/x0;
        
        mx=[mx,log(x0)+(mu_energy-sigma_energy^2/2)*dt];
        sx=[sx,sigma_energy*sqrt(dt)];
        [A1,B1]=pivalue(sx(end),[0.05,0.1]);
        A=[A,A1];
        B=[B,B1];
        para=[energy(j);mu_energy;sigma_energy;dt;w;0;0];
        %[x,fval,exitflag]=fminsearch(@(x) foption(x,para),x0);
        %if exitflag==0 || w==1
            %exitflag
            if alpha_i<100
            x=x0*exp((mu_energy-sigma_energy^2/2)*dt + norminv(alpha_i) * abs(sigma_energy) * sqrt(dt)    );
            else
            x=x0*exp((mu_energy)*dt );
            end
        %end
        %x=x0;
        if x>100
            mx(end)=log(100);
        end
        data_test_opt=[data_test_opt;x];
        mu_P=log(energy(j))+(mu_energy-0.5*sigma_energy^2)*dt;
        sigma_P=sigma_energy*sqrt(dt);
        if sigma_P>0.05
            z=[z,(log(energy(j+1))-mu_P)/sigma_P];
        end
        
        mu_crps=log(x0)+(mu_energy-sigma_energy^2/2)*dt;
        sigma_crps=sigma_energy;
        y_hat=log(energy(j+1));
        
        crps_i_j=sigma_crps*( (y_hat-mu_crps)/sigma_crps* (2*normcdf((y_hat-mu_crps)/sigma_crps)) + ...
            2*normpdf((y_hat-mu_crps)/sigma_crps) - 1/sqrt(pi));
        CRPS_i=[CRPS_i;crps_i_j];
        
end

CRPS=[CRPS,CRPS_i];

CRPS_i=[];
data_test_opt=[];
for j=(number_train+2):(T-dt)
        
        x0=energy(j);
        x0_sample=log(energy(j-10:j));
        mu_energy_sample=(x0_sample(end)-x0_sample(1))/10;
        sigma_energy_sample=std(x0_sample,0);
        mu_energy_sample_bar=mu_energy_sample+sigma_energy_sample^2/2;
        
        %mx_P=[mx_P,log(x0)+(mu_energy_sample_bar-sigma_energy_sample^2/2)*dt];
        %sx_P=[sx_P,sigma_energy_sample*sqrt(dt)];
        
        %[x,fval,exitflag]=fminsearch(@(x) foption(x,para),x0);
        %if exitflag==0 || w==1
            %exitflag
            
            logmu=log(x0)+(mu_energy_sample_bar-sigma_energy_sample^2/2)*dt;
            logsigma=sigma_energy_sample*sqrt(dt);
            %logmu=mx_P(j-(number_train+2)+1);
            %logsigma=sx_P(j-(number_train+2)+1);
            
            
            x=exp(logmu+logsigma*norminv(alpha_i));
            
            %x=x0*exp(mu_energy_sample_bar*dt);
        %end
        %x=x0;
        if x>100
            mx_P(end)=log(100);
        end
        data_test_opt=[data_test_opt;x];
        
        mu_crps=log(x0)+(mu_energy_sample_bar-sigma_energy_sample^2/2)*dt;
        sigma_crps=sigma_energy_sample*sqrt(dt);
        y_hat=log(energy(j+1));
        
        crps_i_j=sigma_crps*( (y_hat-mu_crps)/sigma_crps* (2*normcdf((y_hat-mu_crps)/sigma_crps)) + ...
            2*normpdf((y_hat-mu_crps)/sigma_crps) - 1/sqrt(pi));
        CRPS_i=[CRPS_i;crps_i_j];
        
        
    end
CRPS=[CRPS,CRPS_i];

end

figure
boxplot(CRPS,'Labels',{'Proposed','Pro-P'})
title('CRPS')

%}