
pipeline {
    agent any

    options {
        timestamps()
        disableConcurrentBuilds()
    }

    environment {
        DEPLOY_DIR = '/var/www/face-registration'
        SERVICE_NAME = 'face-registration'
    }

    stages {

        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Validate Project') {
            steps {
                sh '''
                    set -e

                    echo "Checking project files..."

                    test -f Dockerfile
                    test -f docker-compose.yml
                    test -f requirements.txt
                    test -f app/main.py
                    test -f app/config.py
                    test -f app/face_registration.py

                    echo "Project validation successful."
                '''
            }
        }

        stage('Prepare Deployment') {
            steps {
                sh '''
                    set -e

                    mkdir -p "$DEPLOY_DIR/app"
                    mkdir -p "$DEPLOY_DIR/storage"

                    rsync -a --delete app/ "$DEPLOY_DIR/app/"

                    cp Dockerfile "$DEPLOY_DIR/"
                    cp docker-compose.yml "$DEPLOY_DIR/"
                    cp requirements.txt "$DEPLOY_DIR/"

                    echo "Deployment files prepared."
                '''
            }
        }

        stage('Build Registration Service') {
            steps {
                sh '''
                    set -e

                    cd "$DEPLOY_DIR"

                    docker compose build "$SERVICE_NAME"
                '''
            }
        }

        stage('Deploy Registration Service') {
            steps {
                sh '''
                    set -e

                    cd "$DEPLOY_DIR"

                    docker compose up -d \
                        --no-deps \
                        "$SERVICE_NAME"

                    echo "Registration service deployed."
                '''
            }
        }

        stage('Health Check') {
            steps {
                sh '''
                    set -e

                    echo "Checking registration API..."

                    for i in $(seq 1 30); do

                        if docker exec "$SERVICE_NAME" python -c \
                        "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=3)" \
                        2>/dev/null; then

                            echo "Face Registration API is healthy."
                            exit 0
                        fi

                        echo "Waiting for API... attempt $i/30"
                        sleep 2
                    done

                    echo "Health check failed!"

                    docker logs --tail 100 "$SERVICE_NAME"

                    exit 1
                '''
            }
        }
    }

    post {
        success {
            echo 'Face Registration Service deployed successfully!'
        }

        failure {
            echo 'Face Registration deployment failed. Check Jenkins logs.'
        }

        always {
            echo 'Deployment pipeline completed.'
        }
    }
}
