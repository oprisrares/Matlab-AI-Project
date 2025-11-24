function loss = modelLoss(Y, T, classWeights)
    % Replace NaNs in ground truth with zeros, and create mask
    mask = ~isnan(T);
    T(isnan(T)) = 0;

    % Convert classWeights to dlarray with channel dimension "C"
    weights = dlarray(classWeights, "C");

    % Weighted cross-entropy with mask and normalization
    ceLoss = crossentropy(Y, T, weights, Mask=mask, NormalizationFactor="mask-included");

    % Dice loss calculation
    eps = 1e-6;
    intersection = sum(Y .* T, [1 2 3]);
    union = sum(Y + T, [1 2 3]);
    diceLoss = 1 - (2 * intersection + eps) ./ (union + eps);
    diceLoss = mean(diceLoss);

    % Combine losses with equal weight
    loss = 0.5 * ceLoss + 0.5 * diceLoss;
end
