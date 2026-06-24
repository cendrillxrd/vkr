// Глобальные функции и утилиты

// Функция для отображения уведомлений
function showNotification(message, type = 'info') {
    const alertDiv = document.createElement('div');
    alertDiv.className = `alert alert-${type} alert-dismissible fade show position-fixed`;
    alertDiv.style.top = '20px';
    alertDiv.style.right = '20px';
    alertDiv.style.zIndex = '9999';
    alertDiv.style.minWidth = '300px';

    alertDiv.innerHTML = `
        ${message}
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    `;

    document.body.appendChild(alertDiv);

    // Автоматически скрыть через 3 секунды
    setTimeout(() => {
        alertDiv.remove();
    }, 3000);
}

// Функция для форматирования чисел
function formatNumber(number, decimals = 2) {
    return Number(number).toFixed(decimals);
}

// Функция для форматирования процентов
function formatPercent(number, decimals = 1) {
    return Number(number).toFixed(decimals) + '%';
}

// Функция для генерации цветов для графиков
function generateColors(count) {
    const colors = [
        '#FF6384', '#36A2EB', '#FFCE56', '#4BC0C0', '#9966FF',
        '#FF9F40', '#FF6384', '#C9CBCF', '#7BC8A4', '#E8C3B9'
    ];

    if (count <= colors.length) {
        return colors.slice(0, count);
    }

    // Генерируем дополнительные цвета если нужно
    for (let i = colors.length; i < count; i++) {
        const hue = (i * 137.508) % 360;
        colors.push(`hsl(${hue}, 70%, 60%)`);
    }

    return colors;
}

// Функция для создания графика с помощью Chart.js
function createChart(canvasId, type, labels, datasets, options = {}) {
    const ctx = document.getElementById(canvasId).getContext('2d');

    const defaultOptions = {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
            legend: {
                position: 'top',
            },
            tooltip: {
                mode: 'index',
                intersect: false,
            }
        }
    };

    const mergedOptions = { ...defaultOptions, ...options };

    return new Chart(ctx, {
        type: type,
        data: {
            labels: labels,
            datasets: datasets
        },
        options: mergedOptions
    });
}

// Функция для выполнения AJAX запросов
async function apiCall(url, method = 'GET', data = null) {
    const options = {
        method: method,
        headers: {
            'Content-Type': 'application/json',
        }
    };

    if (data && method !== 'GET') {
        options.body = JSON.stringify(data);
    }

    try {
        const response = await fetch(url, options);

        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.detail || 'Request failed');
        }

        return await response.json();
    } catch (error) {
        console.error('API Error:', error);
        throw error;
    }
}

// Функция для фильтрации данных
function applyFilters(datasetId, filters) {
    return apiCall(`/datasets/${datasetId}/filter`, 'POST', { filters });
}

// Функция для генерации графика
function generatePlot(datasetId, plotType, params) {
    return apiCall(`/eda/${datasetId}/generate-plot`, 'POST', {
        plot_type: plotType,
        params: params
    });
}

// Функция для обучения модели
function trainModel(datasetId, config) {
    return apiCall(`/analysis/${datasetId}/train`, 'POST', config);
}

// Функция для получения предсказания
function makePrediction(modelId, data) {
    return apiCall(`/analysis/models/${modelId}/predict`, 'POST', { data });
}

// Файловый менеджер для drag & drop загрузки
class FileUploader {
    constructor(element, options = {}) {
        this.element = element;
        this.options = options;
        this.init();
    }

    init() {
        const dropZone = this.element;

        // Предотвращаем поведение по умолчанию
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, preventDefaults, false);
        });

        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }

        // Подсветка при перетаскивании
        ['dragenter', 'dragover'].forEach(eventName => {
            dropZone.addEventListener(eventName, () => {
                dropZone.classList.add('drag-over');
            });
        });

        ['dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, () => {
                dropZone.classList.remove('drag-over');
            });
        });

        // Обработка дропа файлов
        dropZone.addEventListener('drop', (e) => {
            const files = e.dataTransfer.files;
            this.handleFiles(files);
        });

        // Обработка клика для выбора файла
        dropZone.addEventListener('click', () => {
            const input = document.createElement('input');
            input.type = 'file';
            input.accept = this.options.accept || '.csv,.xlsx,.xls';
            input.onchange = (e) => {
                this.handleFiles(e.target.files);
            };
            input.click();
        });
    }

    handleFiles(files) {
        if (files.length === 0) return;

        Array.from(files).forEach(file => {
            if (this.options.onFileSelected) {
                this.options.onFileSelected(file);
            }
        });
    }
}

// Инициализация при загрузке страницы
document.addEventListener('DOMContentLoaded', function() {
    // Активация всплывающих подсказок Bootstrap
    var tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    var tooltipList = tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });

    // Активация popover
    var popoverTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="popover"]'));
    var popoverList = popoverTriggerList.map(function (popoverTriggerEl) {
        return new bootstrap.Popover(popoverTriggerEl);
    });

    // Инициализация DataTables для таблиц с классом 'datatable'
    $('.datatable').each(function() {
        $(this).DataTable({
            pageLength: 25,
            responsive: true,
            dom: 'Bfrtip',
            buttons: [
                'copy', 'csv', 'excel', 'pdf', 'print'
            ]
        });
    });
});

// Обработка ошибок
window.onerror = function(message, source, lineno, colno, error) {
    console.error('Global error:', {
        message,
        source,
        lineno,
        colno,
        error
    });

    showNotification('An error occurred. Please check the console for details.', 'danger');
};