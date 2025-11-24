imds = imageDatastore('C:\Users\opris\OneDrive\Desktop\ProiectIRA2 BROSKIIIII\New Folder\p_imageTest');
classNames=["nodule","background"];
labelIDs=[255 0];
pxds=pixelLabelDatastore("C:\Users\opris\OneDrive\Desktop\ProiectIRA2 BROSKIIIII\New Folder\p_maskTest",classNames,labelIDs);
ds = pixelLabelImageDatastore(imds, pxds);
%%
numImages = numel(imds.Files);
idx = randperm(numImages);
numTrain = round(0.7 * numImages);
numVal   = round(0.15 * numImages);
numTest  = numImages - numTrain - numVal;
imdsTrain = subset(imds, idx(1:numTrain));
imdsVal   = subset(imds, idx(numTrain+1:numTrain+numVal));
imdsTest  = subset(imds, idx(numTrain+numVal+1:end));
pxdsTrain = subset(pxds, idx(1:numTrain));
pxdsVal   = subset(pxds, idx(numTrain+1:numTrain+numVal));
pxdsTest  = subset(pxds, idx(numTrain+numVal+1:end));
%%
dsTrain = pixelLabelImageDatastore(imdsTrain, pxdsTrain);
dsVal   = pixelLabelImageDatastore(imdsVal, pxdsVal);
%%
imageSize = [256 256 1];  % Modify to match your dataset
numClasses = 2;
%%
resnet50=pretrainedEncoderNetwork('resnet50',3);
layerResnet=layerGraph(resnet50);
newInputLayer=imageInputLayer([256 256 1],'Name','input_1','Normalization','zerocenter');
layerResnet=replaceLayer(layerResnet,'input_1',newInputLayer);
newConvLayer=convolution2dLayer([7 7],64,'Stride',2,'Padding',[3 3 3 3],'Name','conv1');
layerResnet=replaceLayer(layerResnet,'conv1',newConvLayer);
resnet50=dlnetwork(layerResnet);
lgraph = unet(imageSize, numClasses,EncoderDepth=3,EncoderNetwork=resnet50);
%%
options = trainingOptions('adam', ...
    'ExecutionEnvironment', 'gpu', ...
    'InitialLearnRate',1e-3, ...
    'ValidationData',dsVal, ...
    'MaxEpochs',10, ...
    'MiniBatchSize',16, ...
    'ValidationFrequency',10, ...
    'Plots','training-progress');
%%
tbl = countEachLabel(pxds);
imageFreq = tbl.PixelCount ./ tbl.ImagePixelCount;
classWeights = median(imageFreq) ./ imageFreq;
classWeights = classWeights / mean(classWeights);
lossFcn=@(Y,T)modelLoss(Y,T,classWeights);
%%
net = trainnet(dsTrain, lgraph,lossFcn,options);
%%
pxdsResults = semanticseg(imdsTest,net, ...
    Classes=classNames, ...
    MiniBatchSize=4, ...
    WriteLocation=tempdir, ...
    Verbose=false);
%%
metrics = evaluateSemanticSegmentation(pxdsResults,pxdsTest,Verbose=false);
metrics.ClassMetrics;
metrics.DataSetMetrics
%%
B = labeloverlay(I, C);
imshow(B)
title('Predicted Segmentation Overlay');
%%
idx=6;
I = readimage(imdsTest,idx);
I=imresize(I,[256 256]);
C = semanticseg(I,net,Classes=classNames);
expectedResult = readimage(pxdsTest,idx);
actual = uint8(C);
expected = uint8(expectedResult);
imshowpair(actual, expected)
%%
confMatTable = metrics.ConfusionMatrix;   
confMat = confMatTable{:,:};               
confMatNorm = confMat ./ sum(confMat, 2);
heatmap(classNames, classNames, confMatNorm, ...
    'Title','Normalized Confusion Matrix', ...
    'XLabel','Predicted','YLabel','True', ...
    'ColorbarVisible','on');
%%
for idx = 1:numel(imdsTest.Files)
    I = readimage(imdsTest, idx);
    I = imresize(I, [256 256]);
    C = semanticseg(I, net, 'Classes', classNames);
    predMask = (C == "nodule");
    cleanMask = bwareaopen(predMask, 5000);

    %  Connect nearby components with closing (fill small gaps)
    seConnect = strel('disk', 50);  % adjust for larger/smaller gaps
    closedMask = imclose(cleanMask, seConnect);

    %  Smooth jagged edges
    smoothMask = imopen(closedMask, strel('disk', 3));

    % Extract boundaries of final mask
    boundaries = bwboundaries(smoothMask);

    % Load and resize ground truth mask
    GT = readimage(pxdsTest, idx);
    GT = imresize(GT, [256 256], 'nearest');
    gtMask = (GT == "nodule");

    % Plot results
    figure(1); clf;

    subplot(1,3,1);
    imshow(I, []);
    title(sprintf('Original Image (Image %d)', idx));

    subplot(1,3,2);
    imshow(I, []);
    title('Predicted Image');
    hold on;
    for k = 1:length(boundaries)
        b = boundaries{k};
        plot(b(:,2), b(:,1), 'r', 'LineWidth', 2);
    end
    hold off;
    subplot(1,3,3);
    imshow(gtMask);
    title('Ground Truth');

    % Pause for inspection
    disp('Press any key to continue, or Ctrl+C to stop...');
    pause;
end


