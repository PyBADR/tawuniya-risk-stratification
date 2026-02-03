#!/bin/bash
# Tawuniya Risk Stratification - Complete Setup
# Generated: 2026-02-03

set -e  # Exit on error

echo "🚀 Tawuniya Risk Stratification - Project Setup"
echo "================================================"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print status
print_status() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

# Check prerequisites
echo ""
echo "📋 Checking prerequisites..."
echo "----------------------------"

# Check Docker
if command -v docker &> /dev/null; then
    print_status "Docker is installed: $(docker --version)"
else
    print_error "Docker is not installed. Please install Docker first."
    exit 1
fi

# Check Docker Compose
if command -v docker-compose &> /dev/null; then
    print_status "Docker Compose is installed: $(docker-compose --version)"
else
    print_error "Docker Compose is not installed. Please install Docker Compose first."
    exit 1
fi

# Check Python
if command -v python &> /dev/null; then
    print_status "Python is installed: $(python --version)"
elif command -v python3 &> /dev/null; then
    print_status "Python3 is installed: $(python3 --version)"
else
    print_error "Python is not installed. Please install Python 3.10+ first."
    exit 1
fi

# Check Git
if command -v git &> /dev/null; then
    print_status "Git is installed: $(git --version)"
else
    print_error "Git is not installed. Please install Git first."
    exit 1
fi

echo ""
echo "📁 Creating directory structure..."
echo "----------------------------------"

# Create directories (already created, but ensure they exist)
directories=(
    ".github/workflows"
    "api/endpoints"
    "api/middleware"
    "api/models"
    "api/services"
    "configs"
    "data/raw"
    "data/processed"
    "data/external"
    "docs/api"
    "docs/architecture"
    "docs/research"
    "models"
    "notebooks"
    "outputs/figures"
    "outputs/reports"
    "outputs/metrics"
    "scripts/setup"
    "scripts/data_generation"
    "scripts/deployment"
    "src/data/generators"
    "src/data/validators"
    "src/data/loaders"
    "src/features"
    "src/models/baseline"
    "src/models/advanced"
    "src/models/evaluation"
    "src/utils"
    "tests/unit"
    "tests/integration"
    "tests/e2e"
    "init_scripts"
)

for dir in "${directories[@]}"; do
    mkdir -p "$dir"
done
print_status "Directory structure created"

echo ""
echo "📄 Creating configuration files..."
echo "----------------------------------"

# Create .env file from example if it doesn't exist
if [ ! -f ".env" ]; then
    if [ -f ".env.example" ]; then
        cp .env.example .env
        print_status "Created .env from .env.example"
    else
        print_warning ".env.example not found, skipping .env creation"
    fi
else
    print_status ".env already exists"
fi

echo ""
echo "🐍 Setting up Python environment..."
echo "------------------------------------"

# Create virtual environment
if [ ! -d "venv" ]; then
    python -m venv venv || python3 -m venv venv
    print_status "Created virtual environment"
else
    print_status "Virtual environment already exists"
fi

# Activate virtual environment and install dependencies
if [[ "$OSTYPE" == "msys" ]] || [[ "$OSTYPE" == "win32" ]]; then
    source venv/Scripts/activate
else
    source venv/bin/activate
fi

if [ -f "requirements.txt" ]; then
    pip install --upgrade pip
    pip install -r requirements.txt
    print_status "Installed Python dependencies"
else
    print_warning "requirements.txt not found, skipping dependency installation"
fi

echo ""
echo "🔧 Initializing Git repository..."
echo "----------------------------------"

if [ ! -d ".git" ]; then
    git init
    git branch -M main
    print_status "Initialized Git repository"
else
    print_status "Git repository already initialized"
fi

# Create initial commit if no commits exist
if ! git rev-parse HEAD &> /dev/null 2>&1; then
    git add .
    git commit -m "Initial commit: Project structure setup"
    print_status "Created initial commit"
fi

echo ""
echo "🐳 Starting Docker services..."
echo "------------------------------"

# Start Docker containers
docker-compose up -d

# Wait for services to be healthy
echo "Waiting for services to be ready..."
sleep 10

# Check container status
docker-compose ps

echo ""
echo "================================================"
echo "🎉 Setup Complete!"
echo "================================================"
echo ""
echo "Next steps:"
echo "  1. Activate virtual environment: source venv/bin/activate (Linux/Mac) or venv\\Scripts\\activate (Windows)"
echo "  2. Verify Docker containers: docker-compose ps"
echo "  3. Access PgAdmin: http://localhost:5050"
echo "  4. Access Mongo Express: http://localhost:8081"
echo "  5. Run database schema: psql -h localhost -U postgres -d tawuniya_risk -f init_scripts/01_create_schema.sql"
echo ""
echo "Happy coding! 🚀"
