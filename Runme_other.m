clc;
clear;
close all;
warning off;
addpath(genpath(pwd));
rng('default')

data = xlsread('output_data.xlsx');
%%

X = data(1:length(data)-1,:);
Y = data(2:length(data),:);


% 归一化
[inputn,inputps]=mapminmax(X',0,1);
X=inputn';
[outputn,outputps]=mapminmax(Y',0,1);
Y=outputn';

%划分数据集
rand('state',0)
r=randperm(size(X,1));
ntrain =ceil(size(X,1)*0.7) ;          % 70%的为训练集 剩下为测试集
Xtrain = X;       % 训练集输入
Ytrain = Y;       % 训练集输出
Xtest  = X(r(ntrain+1:end),:);   % 测试集输入
Ytest  = Y(r(ntrain+1:end),:);   % 测试集输出


% 随机产生惩罚参数与核参数
C    = 1000*rand;%惩罚参数
par  = 1000*rand;%核参数
ker  = 'rbf';
tol  = 1e-20;
epsi = 1;
%% 单独支持向量机
% 训练
[Beta,NSV,Ktrain,i1] = msvr(Xtrain,Ytrain,ker,C,epsi,par,tol);
% 测试
Ktest = kernelmatrix(ker,Xtest',Xtrain',par);
Ypredtest = Ktest*Beta;

% 计算均方误差
mse_test=sum(sum((Ypredtest-Ytest).^2))/(size(Ytest,1)*size(Ytest,2))

% 反归一化
yuce=mapminmax('reverse',Ypredtest',outputps);yuce=yuce';
zhenshi=mapminmax('reverse',Ytest',outputps);zhenshi=zhenshi';

%% 粒子群优化多输出支持向量机
[y ,trace]=psoformsvm(Xtrain,Ytrain,Xtest,Ytest);

%利用得到最优惩罚参数与核参数重新训练一次支持向量机
C    = y(1);%惩罚参数
par  = y(2);%核参数
[Beta,NSV,Ktrain,i1] = msvr(Xtrain,Ytrain,ker,C,epsi,par,tol);
Ktest = kernelmatrix(ker,Xtest',Xtrain',par);
Ypredtest_pso = Ktest*Beta;
%误差
pso_mse_test=sum(sum((Ypredtest_pso-Ytest).^2))/(size(Ytest,1)*size(Ytest,2))
%反归一化
yuce_pso=mapminmax('reverse',Ypredtest_pso',outputps);yuce_pso=yuce_pso';
%%

figure
plot(trace,'-b^',...
    'LineWidth',1,...
    'MarkerSize',6,...
    'MarkerEdgeColor','k',...
    'MarkerFaceColor',[0.2,0.9,0.5]);

xlabel('迭代次数')
ylabel('适应度值')
title('psosvm适应度曲线（寻优曲线）')

mse_values = sum((yuce_pso - zhenshi).^2, 2) / size(zhenshi, 2);
[sorted_mse, sorted_indices] = sort(mse_values);
top_10_indices = sorted_indices(1:10);
t = 0:1:23;

for i = 1:10
    index = top_10_indices(i);
    figure; hold on; grid on;
    axis([0 23 -inf inf]);
    plot(t, yuce(index, :), '-bs', 'LineWidth', 1, 'MarkerSize', 6, ...
         'MarkerEdgeColor', 'k', 'MarkerFaceColor', [0.9, 0.0, 0.0]);
    plot(t, yuce_pso(index, :), '-mo', 'LineWidth', 1, 'MarkerSize', 6, ...
         'MarkerEdgeColor', 'k', 'MarkerFaceColor', [0.5, 0.9, 0.0]);
    plot(t, zhenshi(index, :), '-r>', 'LineWidth', 1, 'MarkerSize', 6, ...
         'MarkerEdgeColor', 'k', 'MarkerFaceColor', [0.9, 0.9, 0.0]);
    legend('svm预测值', 'psosvm预测值', '真实值');
    title(['优化前后，第' num2str(i) '组数据']);
    xlabel('时刻');
    ylabel('负荷');
end
