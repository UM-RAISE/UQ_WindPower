function [ s,b,rho ] = dykalfit( Speed, number_train, t, dt,Error_theta_diag,Error_observation,T0 )
%DYKALFIT Summary of this function goes here
%   Detailed explanation goes here
smax=max(Speed(1:number_train))*2;
T=length(Speed);
n50=ceil((T-number_train)/T0);
k=1;
S1=Speed(1+k*T0-T0:number_train+T0*k);
[s0, b0,rho0 ] = kalfit( S1, number_train, t, dt,Error_theta_diag,Error_observation );
s=s0;b=b0;rho=rho0;
for k=2:1:(n50-1)
    S1=Speed(1+k*T0-T0:number_train+T0*k);
    [s0, b0,rho0 ] = kalfit( S1, number_train, t, dt,Error_theta_diag,Error_observation );
    s=[s;s0(end-T0+1:end)];b=[b;b0(end-T0+1:end)];rho=[rho;rho0(end-T0+1:end)];
end
k=n50;m=min([T,number_train+T0*k]);
S1=Speed(1+k*T0-T0:m);
[s0, b0,rho0 ] = kalfit( S1, number_train, t, dt,Error_theta_diag,Error_observation );
m=T-(number_train+T0*(k-1));
s=[s;s0(end-m+1:end)];b=[b;b0(end-m+1:end)];rho=[rho;rho0(end-m+1:end)];
s=(s<=smax).*s+(s>smax)*smax;
end

