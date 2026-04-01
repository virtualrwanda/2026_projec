let updateInterval;
let probabilityChart;

// Initialize chart when page loads
document.addEventListener('DOMContentLoaded', () => {
    const ctx = document.getElementById('probabilityChart').getContext('2d');
    probabilityChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Normal', 'Overheating', 'Winding Fault', 'Insulation Degradation', 'Core Fault', 'Partial Discharge'],
            datasets: [{
                label: 'Probability (%)',
                data: [0, 0, 0, 0, 0, 0],
                backgroundColor: 'rgba(99, 102, 241, 0.5)',
                borderColor: 'rgb(99, 102, 241)',
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    title: {
                        display: true,
                        text: 'Probability (%)'
                    }
                }
            }
        }
    });
    
    // Start updating data
    updateData();
    updateInterval = setInterval(updateData, 5000);
});

async function updateData() {
    try {
        const response = await fetch('/api/random-sample');
        const data = await response.json();
        
        // Update status card
        updateStatusCard(data);
        
        // Update metrics
        updateMetrics(data.features);
        
        // Update probability chart
        updateChart(data.all_probabilities);
        
        // Update feature importance
        updateFeatureImportance(data.top_features);
        
        // Update readings table
        updateReadingsTable(data.features);
        
    } catch (error) {
        console.error('Error fetching data:', error);
    }
}

function updateStatusCard(data) {
    const statusCard = document.getElementById('statusCard');
    const statusIcon = document.getElementById('statusIcon');
    const statusText = document.getElementById('statusText');
    const confidenceText = document.getElementById('confidenceText');
    const severityBadge = document.getElementById('severityBadge');
    
    // Update based on prediction
    const prediction = data.prediction;
    const severity = data.severity;
    const confidence = data.probability;
    
    // Set icon and color
    let iconClass = 'fas fa-check-circle text-green-500';
    let bgClass = 'bg-green-50';
    let textClass = 'text-green-700';
    
    if (prediction !== 'Normal') {
        if (severity === 'critical') {
            iconClass = 'fas fa-bell text-red-500';
            bgClass = 'bg-red-50';
            textClass = 'text-red-700';
        } else if (severity === 'high') {
            iconClass = 'fas fa-exclamation-triangle text-orange-500';
            bgClass = 'bg-orange-50';
            textClass = 'text-orange-700';
        } else {
            iconClass = 'fas fa-exclamation-triangle text-yellow-500';
            bgClass = 'bg-yellow-50';
            textClass = 'text-yellow-700';
        }
    }
    
    statusIcon.innerHTML = `<i class="${iconClass} text-6xl"></i>`;
    statusCard.className = `text-center p-8 rounded-lg transition-all ${bgClass}`;
    statusText.className = `text-2xl font-bold mb-2 ${textClass}`;
    statusText.textContent = prediction;
    confidenceText.textContent = `Confidence: ${confidence}%`;
    
    // Add severity badge
    if (prediction !== 'Normal') {
        severityBadge.innerHTML = `
            <span class="inline-block px-3 py-1 rounded-full ${bgClass} ${textClass} text-sm font-semibold">
                Severity: ${severity.toUpperCase()}
            </span>
        `;
    } else {
        severityBadge.innerHTML = '';
    }
}

function updateMetrics(features) {
    // Update key metrics if they exist in the features
    if (features.Temperature_C) {
        document.getElementById('tempMetric').textContent = `${features.Temperature_C.toFixed(1)}°C`;
    }
    if (features.Vibration_g) {
        document.getElementById('vibMetric').textContent = `${features.Vibration_g.toFixed(2)} g`;
    }
    if (features.THD_Current_pct) {
        document.getElementById('thdMetric').textContent = `${features.THD_Current_pct.toFixed(2)}%`;
    }
    if (features.H2_ppm) {
        document.getElementById('h2Metric').textContent = `${features.H2_ppm.toFixed(0)} ppm`;
    }
}

function updateChart(probabilities) {
    const labels = ['Normal', 'Overheating', 'Winding Fault', 'Insulation Degradation', 'Core Fault', 'Partial Discharge'];
    const data = labels.map(label => probabilities[label] || 0);
    
    probabilityChart.data.datasets[0].data = data;
    probabilityChart.update();
}

function updateFeatureImportance(topFeatures) {
    const featureList = document.getElementById('featureList');
    
    if (!topFeatures || topFeatures.length === 0) {
        featureList.innerHTML = '<div class="text-center text-gray-500">No feature importance data available</div>';
        return;
    }
    
    let html = '';
    topFeatures.forEach(([feature, importance]) => {
        const percentage = (importance * 100).toFixed(1);
        html += `
            <div>
                <div class="flex justify-between text-sm mb-1">
                    <span class="font-medium">${feature}</span>
                    <span class="text-gray-600">${percentage}%</span>
                </div>
                <div class="w-full bg-gray-200 rounded-full h-2">
                    <div class="bg-indigo-600 h-2 rounded-full" style="width: ${percentage}%"></div>
                </div>
            </div>
        `;
    });
    
    featureList.innerHTML = html;
}

function updateReadingsTable(features) {
    const tbody = document.getElementById('readingsTable');
    
    // Select important features to display
    const importantFeatures = [
        'Temperature_C', 'VoltagePrimary_V', 'CurrentPrimary_A', 
        'Vibration_g', 'THD_Current_pct', 'H2_ppm'
    ];
    
    let html = '';
    for (const feature of importantFeatures) {
        if (features[feature] !== undefined) {
            const value = features[feature];
            let unit = '';
            let status = 'Normal';
            let statusClass = 'text-green-600';
            
            // Determine unit and status based on feature
            if (feature === 'Temperature_C') {
                unit = '°C';
                if (value > 100) status = 'Critical';
                else if (value > 80) status = 'Warning';
                if (value > 80) statusClass = 'text-red-600';
                else if (value > 80) statusClass = 'text-orange-600';
            } else if (feature === 'Vibration_g') {
                unit = 'g';
                if (value > 2.5) status = 'Warning';
                if (value > 2.5) statusClass = 'text-orange-600';
            } else if (feature === 'THD_Current_pct') {
                unit = '%';
                if (value > 5) status = 'Warning';
                if (value > 5) statusClass = 'text-orange-600';
            } else if (feature === 'H2_ppm') {
                unit = 'ppm';
                if (value > 150) status = 'Warning';
                if (value > 150) statusClass = 'text-orange-600';
            } else if (feature === 'VoltagePrimary_V') {
                unit = 'V';
            } else if (feature === 'CurrentPrimary_A') {
                unit = 'A';
            }
            
            html += `
                <tr>
                    <td class="px-6 py-4 whitespace-nowrap text-sm font-medium text-gray-900">${feature.replace(/_/g, ' ')}</td>
                    <td class="px-6 py-4 whitespace-nowrap text-sm text-gray-900">${value.toFixed(2)}</td>
                    <td class="px-6 py-4 whitespace-nowrap text-sm text-gray-500">${unit}</td>
                    <td class="px-6 py-4 whitespace-nowrap text-sm ${statusClass} font-medium">${status}</td>
                </tr>
            `;
        }
    }
    
    tbody.innerHTML = html;
}

// Cleanup interval on page unload
window.addEventListener('beforeunload', () => {
    if (updateInterval) {
        clearInterval(updateInterval);
    }
});