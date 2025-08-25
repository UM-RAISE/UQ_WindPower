function [s, b,rho ] = kalfit( Speed, number_train, t, dt,Error_theta_diag,Error_observation )
%KALFIT Summary of this function goes here
%   Detailed explanation goes here
t=t;
b=[];rho=[];x=[];
%INITIALIZATION
t_now=number_train+1;
T=length(Speed);
SimgaSquare0=[];
MuS0 = [];
start=max([t,number_train-1001]);
for t_past=(start+1):(t_now-dt)
    MS= (mean(log(Speed(t_past+dt-t:t_past+dt)./Speed((t_past-t):t_past)))*(1/dt));
    SimgaS=std(log(Speed(t_past+dt-t:t_past+dt)./Speed((t_past -t):t_past)))*(1/dt);
    MuS = MS+0.5*(SimgaS).^2 ;
    MuS0=[MuS,MuS0];
    SimgaSquare0=[SimgaS^2,SimgaSquare0];
end    
theta_initial=[mean(MuS0),mean(SimgaSquare0)];
P_initial=cov(MuS0,SimgaSquare0);
x_initial=mean(log(Speed(t_now-t:t_now)));
Px_initial=var(log(Speed(t_now-t:t_now)));
x=[x,x_initial];

%Errors
Error_theta=diag(Error_theta_diag);
%Error_observation=Error_observation;

for t_now= (number_train+1):T
    %display(t_now);
    %PREDICT
    theta_predict=theta_initial;
    P_predict=P_initial+Error_theta;
    x_predict=x_initial+(theta_predict(1) - 0.5* theta_predict(2))*dt;
    Px_predict= Px_initial + dt*(theta_predict(2));
    b=[b;theta_predict(1)];
    rho=[rho;real(sqrt(theta_predict(2)))];
    
    if t_now==T
        break;
    end
    %UPDATE
    KalmanGain_x=Px_predict/(Px_predict+ Error_observation) ;
    x_update= x_predict + KalmanGain_x *( log(Speed(t_now+dt))-(x_predict+theta_predict(1)-0.5*(theta_predict(2))));
    Px_update=Px_predict - KalmanGain_x * Px_predict;
    KalmanGain_theta= P_predict*[dt,-0.5*dt]'/([dt,-0.5*dt]* P_predict* [dt,-0.5*dt]'+ Error_observation);
    %theta_update= theta_predict + (KalmanGain_theta*(x_update-(x_predict+theta_predict(1)-0.5*(theta_predict(2)))))';
    theta_update= theta_predict + (KalmanGain_theta*(log(Speed(t_now+dt))-(x_predict)))';
    P_update= P_predict - (KalmanGain_theta*[dt,-0.5*dt]*P_predict);
    
    theta_initial=theta_update ;P_initial=P_update ;x_initial=x_update;Px_initial=Px_update;
    x=[x;x_update];

end
x=[mean(x)*ones(number_train,1);x];
s=exp(x);
b=[mean(b)*ones(number_train,1);b];
rho=[mean(rho)*ones(number_train,1);rho];
end

